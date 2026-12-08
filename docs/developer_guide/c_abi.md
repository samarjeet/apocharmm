# C ABI {#c_abi}

The C ABI is apoCHARMM's C interface. It is built as `libapocharmm_c.so`, its
public headers are in `capi/include/apocharmm_c/`, and the Python package calls
it through `ctypes`. Other programs can link against it directly.

The same rules hold throughout:

- Every object is an opaque handle. A function that creates a handle, such as
  a `_create` function or `apo_atom_selector_select()`, writes it to its first
  argument. The caller releases the handle with the matching `_destroy`
  function, which accepts `NULL`.
- Every function except the `_destroy` functions and `apo_last_error()`
  returns an [apo_status](@ref apo_status). After a failure,
  [apo_last_error()](@ref apo_last_error()) returns the calling thread's error
  message.
- A base view, such as [apo_cuda_integrator](@ref c_apo_cuda_integrator) or
  [apo_subscriber](@ref apo_subscriber), is borrowed from a concrete handle
  with the handle's `_as_` function. A view has no destroy function and stays
  valid only while its concrete handle is alive.

Each entry below links to the internals page of its subsystem, which describes
the handle's ownership, errors, and implementation.

## Errors and Enumerations

- [apo_status](@ref apo_status) and [apo_last_error()](@ref apo_last_error())
  report failures. See
  [ApoCharmmError Internals](@ref apocharmm_error_internals).
- [apo_pbc](@ref apo_pbc) selects the periodic boundary condition, and
  [apo_crystal_type](@ref apo_crystal_type) the crystal symmetry. See
  [CharmmContext Internals](@ref charmm_context_internals).
- [apo_minimization_exit_reason](@ref apo_minimization_exit_reason) reports
  why a minimization stopped. See
  [CUDA Minimizers Internals](@ref cuda_minimizers_internals).
- [apo_distance_restraint_condition](@ref apo_distance_restraint_condition)
  selects the one-sided activation of a distance-restraint term. See
  [DistanceRestraintForce Internals](@ref distance_restraint_force_internals).
- [apo_geometric_restraint_activation](@ref apo_geometric_restraint_activation)
  and
  [apo_geometric_restraint_selection_mode](@ref apo_geometric_restraint_selection_mode)
  configure a geometric restraint term. See
  [GeometricRestraintForce Internals](@ref geometric_restraint_force_internals).

## Molecular Input and Topology

- [apo_charmm_psf](@ref apo_charmm_psf) holds the topology read from a PSF
  file. See [CharmmPSF Internals](@ref charmm_psf_internals).
- [apo_charmm_parameters](@ref apo_charmm_parameters) holds force-field
  parameters, read from one file by `apo_charmm_parameters_create()` or from
  several by `apo_charmm_parameters_create_from_files()`. See
  [CharmmParameters Internals](@ref charmm_parameters_internals).
- [apo_charmm_crd](@ref apo_charmm_crd) holds the coordinates read from a
  CHARMM coordinate file. See
  [CharmmCrd and Coordinates Internals](@ref coordinates_internals).

## Simulation State and Force Configuration

- [apo_charmm_context](@ref apo_charmm_context) owns the molecular state and
  evaluates the forces. See
  [CharmmContext Internals](@ref charmm_context_internals).
- [apo_force_manager](@ref apo_force_manager) owns the force terms and reports
  the potential energy, the forces, and the virial. See
  [ForceManager Internals](@ref force_manager_internals).
- [apo_harmonic_restraint_force](@ref apo_harmonic_restraint_force),
  [apo_harmonic_center_of_mass_restraint_force](@ref apo_harmonic_center_of_mass_restraint_force),
  [apo_distance_restraint_force](@ref apo_distance_restraint_force), and
  [apo_geometric_restraint_force](@ref apo_geometric_restraint_force) are the
  restraints. Each header also declares the `apo_force_manager_subscribe_*`
  and `apo_force_manager_unsubscribe_*` functions for its restraint. See
  [HarmonicRestraintForce Internals](@ref harmonic_restraint_force_internals),
  [HarmonicCenterOfMassRestraintForce Internals](@ref harmonic_center_of_mass_restraint_force_internals),
  [DistanceRestraintForce Internals](@ref distance_restraint_force_internals),
  and
  [GeometricRestraintForce Internals](@ref geometric_restraint_force_internals).

## CUDA Integrators

- [apo_cuda_integrator](@ref c_apo_cuda_integrator) is the base view with the
  functions every integrator shares.
- [apo_cuda_leap_frog_integrator](@ref c_apo_cuda_leap_frog_integrator),
  [apo_cuda_velocity_verlet_integrator](@ref c_apo_cuda_velocity_verlet_integrator),
  [apo_cuda_nose_hoover_integrator](@ref c_apo_cuda_nose_hoover_integrator),
  [apo_cuda_langevin_thermostat_integrator](@ref c_apo_cuda_langevin_thermostat_integrator),
  and
  [apo_cuda_langevin_piston_integrator](@ref c_apo_cuda_langevin_piston_integrator)
  are the concrete integrators.

See [CUDA Integrators Internals](@ref cuda_integrators_internals).

## CUDA Minimizers

- [apo_cuda_minimizer](@ref c_apo_cuda_minimizer) is the base view with the
  functions both minimizers share.
- [apo_cuda_steepest_descent_minimizer](@ref c_apo_cuda_steepest_descent_minimizer)
  and [apo_cuda_abnr_minimizer](@ref c_apo_cuda_abnr_minimizer) are the
  concrete minimizers.

See [CUDA Minimizers Internals](@ref cuda_minimizers_internals).

## Atom Selection

- [apo_atom_selector](@ref apo_atom_selector) evaluates selection expressions
  against a PSF. `apo_atom_selector_select()` creates an
  [apo_atom_selection](@ref apo_atom_selection), and
  `apo_atom_selector_select_atom()` creates an
  [apo_atom_reference](@ref apo_atom_reference) to exactly one atom. See
  [Atom Selection Internals](@ref atom_selection_internals).

## Output Subscribers

- [apo_subscriber](@ref apo_subscriber) is the base view with the report
  frequency.
- [apo_dcd_subscriber](@ref apo_dcd_subscriber),
  [apo_restart_subscriber](@ref apo_restart_subscriber), and
  [apo_dyna_subscriber](@ref apo_dyna_subscriber) write DCD trajectories,
  restart files, and `DYNA` energy blocks.

See [Subscriber Internals](@ref subscriber_internals).

## Timing

- [apo_timer](@ref c_apo_timer) measures elapsed and processor time.
- [apo_timer_profile_set_report_enabled](@ref apo_timer_profile_set_report_enabled),
  [apo_timer_profile_is_report_enabled](@ref apo_timer_profile_is_report_enabled),
  and [apo_timer_profile_print_report](@ref apo_timer_profile_print_report)
  turn the report printed at exit on or off, tell whether it is on, and print
  it on request.

See [Timer Internals](@ref timer_internals).
