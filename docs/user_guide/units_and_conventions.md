# Units and Conventions {#units_and_conventions}

[TOC]

## Units

apoCHARMM uses CHARMM's units. Lengths are in angstroms, energies in
kilocalories per mole, masses in atomic mass units, and charges in elementary
charges. Time steps are given in picoseconds, while velocities are in
angstroms per AKMA time unit, where one AKMA time unit is 0.0488882129
picoseconds.

| Quantity | Unit | Described on |
|---|---|---|
| Coordinates, box lengths, distances, cutoffs | angstrom | [CharmmCrd](@ref coordinates), [CharmmContext](@ref charmm_context) |
| Potential energy and restraint energies | kilocalories per mole | [ForceManager](@ref force_manager) |
| Forces | kilocalories per mole per angstrom | [ForceManager](@ref force_manager) |
| Virial | kilocalories per mole | [ForceManager](@ref force_manager) |
| Masses | atomic mass unit | [CharmmPsf](@ref charmm_psf) |
| Charges | elementary charge | [CharmmPsf](@ref charmm_psf) |
| Velocities | angstrom per AKMA time unit | [CharmmContext](@ref charmm_context) |
| Time step | picosecond | [CUDA Integrators](@ref cuda_integrators) |
| Temperature | kelvin | [CUDA Integrators](@ref cuda_integrators) |
| Pressure | atmosphere | [CUDA Integrators](@ref cuda_integrators) |
| Surface tension | dyne per centimeter | [CUDA Integrators](@ref cuda_integrators) |
| Friction coefficients | inverse picosecond | [CUDA Integrators](@ref cuda_integrators) |
| Ewald `kappa` | inverse angstrom | [CharmmContext](@ref charmm_context) |
| Wall and processor times | second | [Timer and Timer Report](@ref timer) |

The units of a restraint's force constant depend on its energy expression and
are given on the restraint's page. Parameter files use CHARMM's units, which
[CharmmParameters](@ref charmm_parameters) lists.

## Conventions

- The restraint pages write their equations for the potential-energy
  gradient, which apoCHARMM accumulates internally. `ForceManager.getForces()`
  returns the physical forces, the negative of that gradient.
- Atom indices are zero-based and follow the PSF atom order. The one exception
  is the `BYNU` selection keyword, which takes CHARMM's one-based atom numbers
  (see [Atom Selection and Atom References](@ref atom_selection)).
- Tensors are row-major 3-by-3: `xx xy xz`, `yx yy yz`, `zx zy zz`. The
  pressure and virial getters return three rows of three values.
- Getters return new Python lists or tuples, so changing a returned value does
  not change apoCHARMM's state.
- Each restraint stores its energy under a fixed term name, which is also the
  default tag of its subscription: `harm` for
  [HarmonicRestraintForce](@ref harmonic_restraint_force), `hmcm` for
  [HarmonicCenterOfMassRestraintForce](@ref harmonic_center_of_mass_restraint_force),
  `resd` for [DistanceRestraintForce](@ref distance_restraint_force), and
  `mmfp` for [GeometricRestraintForce](@ref geometric_restraint_force).
- Objects that hold native resources have `close()` and work in a `with`
  block. Unsubscribe a restraint or a subscriber before closing it.
- A failure inside the library raises `apocharmm.ApoCharmmError`; a problem
  that Python detects before the call raises `TypeError` or `ValueError`, and
  using a closed object raises `RuntimeError` (see
  [ApoCharmmError](@ref apocharmm_error)).
- Where apoCHARMM differs from CHARMM on purpose, the page of the feature says
  so and names the setting that restores CHARMM's behavior when there is one.

## File Formats

apoCHARMM reads CHARMM parameter and stream files, PSF files, CHARMM
coordinate cards and velocity files, and CHARMM restart files for continuing a
run. It writes DCD trajectories, CHARMM-formatted restart files, extended
CHARMM coordinate cards, and CHARMM's `ENER` and `DYNA` energy tables and
minimization tables.
