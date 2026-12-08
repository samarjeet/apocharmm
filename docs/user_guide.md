# User Guide {#user_guide}

There is one page per subsystem, in the order a simulation uses them. Each page
shows how to use the subsystem from Python: what it does and what it does not
support, a short example, how to set it up, its data and units, its behavior
and limitations, and the example scripts that use it. The C++ interface, the C
ABI, ownership, error categories, and the implementation are on the matching
page of the [Developer Guide](@ref developer_guide).

**Conventions**

- @subpage units_and_conventions

**Input Files**

- @subpage charmm_parameters
- @subpage charmm_psf
- @subpage coordinates

**System**

- @subpage charmm_context
- @subpage force_manager

**Atom Selection**

- @subpage atom_selection

**Restraints**

- @subpage harmonic_restraint_force
- @subpage harmonic_center_of_mass_restraint_force
- @subpage distance_restraint_force
- @subpage geometric_restraint_force

**Minimization**

- @subpage cuda_minimizers

**Dynamics**

- @subpage cuda_integrators

**Output**

- @subpage subscriber

**Timing**

- @subpage timer

**Errors**

- @subpage apocharmm_error
