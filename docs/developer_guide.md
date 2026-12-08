# Developer Guide {#developer_guide}

These pages are for people working on apoCHARMM itself. They describe how the
library is put together, the conventions that new code follows, and the C ABI,
and for each subsystem the native C++ interface, ownership, errors, and
implementation that the [User Guide](@ref user_guide) leaves out.

**Overview**

- @subpage architecture
- @subpage coding_conventions
- @subpage c_abi

**Subsystem Internals**

- @subpage charmm_parameters_internals
- @subpage charmm_psf_internals
- @subpage coordinates_internals
- @subpage charmm_context_internals
- @subpage force_manager_internals
- @subpage atom_selection_internals
- @subpage harmonic_restraint_force_internals
- @subpage harmonic_center_of_mass_restraint_force_internals
- @subpage distance_restraint_force_internals
- @subpage geometric_restraint_force_internals
- @subpage cuda_minimizers_internals
- @subpage cuda_integrators_internals
- @subpage subscriber_internals
- @subpage timer_internals
- @subpage apocharmm_error_internals

**Native Containers**

The GPU code works on arrays that `CudaContainer` pairs as a host copy and a
device copy, with the device memory held by a `DeviceVector`.

- @subpage cuda_container
- @subpage device_vector
