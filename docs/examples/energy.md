# Energy Evaluation {#example_energy}

`examples/energy.py` reads a box of water from CHARMM files and prints the
potential energy of its starting coordinates. It is the shortest complete
script: parameters, topology, and coordinates go into a context, and one call
evaluates the forces.

## Running the Script

```text
python3 examples/energy.py
```

## The Script

@include energy.py

## What to Look For

The script reads the water and ion parameters from
`toppar/toppar_water_ions.str`, the topology from `test/data/waterbox.psf`, and
the coordinates from `test/data/waterbox.crd`. A context built from a PSF and
parameters creates its own force manager, and setting the box completes its
set-up.

`calculatePotentialEnergy(True)` computes the forces, the potential energy, and
the virial, and writes an `ENER` energy table to standard output. Its `ENER>`
line has the total potential energy (`ENERgy`), the change since the previous
table (`Delta-E`), and the RMS gradient (`GRMS`). The lines after it split the
energy into groups: `INTERN>` for the internal terms, `EXTERN>` for the van der
Waals and electrostatic terms, and `EWALD>` for the Ewald sums. The header
lines above them name each column, and a group whose terms are all zero is left
out.

## Related Pages

- [CharmmParameters](@ref charmm_parameters) reads the parameter file.
- [CharmmPsf](@ref charmm_psf) reads the topology.
- [CharmmCrd](@ref coordinates) reads the coordinates.
- [CharmmContext](@ref charmm_context) holds the system and evaluates it.
