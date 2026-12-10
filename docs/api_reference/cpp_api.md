# C++ API {#cpp_api}

The native library is written in C++ and CUDA, with its headers in `include/`.
The C ABI and the Python package are built on the classes below. Each entry
links to the internals page of its subsystem in the Developer Guide.

## Errors and Enumerations

- [ApoCharmmError](@ref ApoCharmmError) and
  [ApoCharmmErrorCode](@ref ApoCharmmErrorCode) carry native failures.
  [GetApoCharmmErrorCodeName()](@ref GetApoCharmmErrorCodeName()) names a code,
  and [APOCHARMM_THROW](@ref APOCHARMM_THROW) and
  [APOCHARMM_REQUIRE](@ref APOCHARMM_REQUIRE) throw an error, the second only
  when its condition is false, and [APOCHARMM_WARN](@ref APOCHARMM_WARN) and
  [WriteApoCharmmWarning()](@ref WriteApoCharmmWarning()) print a warning
  banner. See [ApoCharmmError Internals](@ref apocharmm_error_internals).
- [PBC](@ref PBC) selects the periodic boundary condition, and
  [CRYSTAL](@ref CRYSTAL) the crystal symmetry. See
  [CharmmContext Internals](@ref charmm_context_internals).
- [MinimizationExitReason](@ref MinimizationExitReason) reports why a
  minimization stopped. See
  [CUDA Minimizers Internals](@ref cuda_minimizers_internals).

## Molecular Input and Topology

- [CharmmPSF](@ref CharmmPSF) reads and stores the topology, with the records
  [Bond](@ref Bond), [Angle](@ref Angle), [Dihedral](@ref Dihedral), and
  [CrossTerm](@ref CrossTerm), and the pair lists in
  [InclusionExclusion](@ref InclusionExclusion). See
  [CharmmPSF Internals](@ref charmm_psf_internals).
- [CharmmParameters](@ref CharmmParameters) reads and stores force-field
  parameters. Its records are [BondKey](@ref BondKey),
  [BondValues](@ref BondValues), [AngleKey](@ref AngleKey),
  [AngleValues](@ref AngleValues), [DihedralKey](@ref DihedralKey),
  [DihedralValues](@ref DihedralValues),
  [ImDihedralValues](@ref ImDihedralValues), [CmapKey](@ref CmapKey),
  [CmapValues](@ref CmapValues), [VdwParameters](@ref VdwParameters), and
  [NBFixParameters](@ref NBFixParameters), and it returns its tables as
  [BondedParamsAndLists](@ref BondedParamsAndLists) and
  [VdwParamsAndTypes](@ref VdwParamsAndTypes). See
  [CharmmParameters Internals](@ref charmm_parameters_internals).
- [Coordinates](@ref Coordinates) holds coordinates on the host, and its
  subclass [CharmmCrd](@ref CharmmCrd) reads them from a CHARMM coordinate
  file. See [CharmmCrd and Coordinates Internals](@ref coordinates_internals).

## Simulation State and Force Configuration

- [CharmmContext](@ref CharmmContext) owns the molecular state and drives the
  force evaluation. See
  [CharmmContext Internals](@ref charmm_context_internals).
- [ForceManager](@ref ForceManager) owns the force terms and adds up their
  energies, forces, and virials. It reaches each subscribed force through a
  [ForceView](@ref ForceView). See
  [ForceManager Internals](@ref force_manager_internals).
- [HarmonicRestraintForce](@ref HarmonicRestraintForce),
  [HarmonicCenterOfMassRestraintForce](@ref HarmonicCenterOfMassRestraintForce),
  [DistanceRestraintForce](@ref DistanceRestraintForce), and
  [GeometricRestraintForce](@ref GeometricRestraintForce) are the restraints
  that a force manager can subscribe. See
  [HarmonicRestraintForce Internals](@ref harmonic_restraint_force_internals),
  [HarmonicCenterOfMassRestraintForce Internals](@ref harmonic_center_of_mass_restraint_force_internals),
  [DistanceRestraintForce Internals](@ref distance_restraint_force_internals),
  and
  [GeometricRestraintForce Internals](@ref geometric_restraint_force_internals).

## CUDA Integrators

- [CudaIntegrator](@ref CudaIntegrator) is the base class of every integrator.
- [CudaLeapFrogIntegrator](@ref CudaLeapFrogIntegrator) and
  [CudaVelocityVerletIntegrator](@ref CudaVelocityVerletIntegrator) derive from
  it directly.
  [CudaNoseHooverIntegrator](@ref CudaNoseHooverIntegrator),
  [CudaLangevinThermostatIntegrator](@ref CudaLangevinThermostatIntegrator),
  and [CudaLangevinPistonIntegrator](@ref CudaLangevinPistonIntegrator) derive
  from the leapfrog integrator.
- [CudaNoseHooverThermostat](@ref CudaNoseHooverThermostat) is the heat bath of
  the Nose-Hoover integrator and the piston,
  [CudaLangevinPistonBarostat](@ref CudaLangevinPistonBarostat) holds the
  piston's box degrees of freedom, and
  [CudaPressureCalculator](@ref CudaPressureCalculator) computes the pressure
  of every integrator.

See [CUDA Integrators Internals](@ref cuda_integrators_internals).

## CUDA Minimizers

- [CudaMinimizer](@ref CudaMinimizer) is the base class of the minimizers.
- [CudaSteepestDescentMinimizer](@ref CudaSteepestDescentMinimizer) and
  [CudaABNRMinimizer](@ref CudaABNRMinimizer) derive from it.

See [CUDA Minimizers Internals](@ref cuda_minimizers_internals).

## Atom Selection

- [AtomSelector](@ref AtomSelector) evaluates selection expressions against a
  PSF into an [AtomSelection](@ref AtomSelection) or an
  [AtomReference](@ref AtomReference) to exactly one atom.
- [SelectionTokenizer](@ref SelectionTokenizer),
  [SelectionToken](@ref SelectionToken),
  [SelectionTokenType](@ref SelectionTokenType), and
  [SelectionParser](@ref SelectionParser) implement the expression language.

See [Atom Selection Internals](@ref atom_selection_internals).

## Output Subscribers

- [Subscriber](@ref Subscriber) is the base class of the output subscribers.
- [DcdSubscriber](@ref DcdSubscriber),
  [RestartSubscriber](@ref RestartSubscriber), and
  [DynaSubscriber](@ref DynaSubscriber) write DCD trajectories, restart files,
  and `DYNA` energy blocks.

See [Subscriber Internals](@ref subscriber_internals).

## Timing

- [Timer](@ref Timer) measures elapsed and processor time.
- [TimerProfile](@ref TimerProfile) collects the timer profile and the
  dynamics throughput, and prints the end-of-run report.

See [Timer Internals](@ref timer_internals).

## CUDA Containers

- [CudaContainer](@ref CudaContainer) holds an array as a host copy and a
  device copy that are synchronized explicitly.
- [DeviceVector](@ref DeviceVector) owns a contiguous array in device memory.

See [CudaContainer](@ref cuda_container) and [DeviceVector](@ref device_vector).
