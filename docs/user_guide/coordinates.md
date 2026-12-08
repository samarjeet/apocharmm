# CharmmCrd {#coordinates}

[TOC]

## Purpose

`apocharmm.CharmmCrd` reads atom coordinates from a CHARMM coordinate file in
the standard or extended CRD/COR format. A [CharmmContext](@ref charmm_context)
takes its starting coordinates from it with `setCoordinates()`.

## Restrictions

- Only the X, Y, and Z fields are kept, in file order. Residue and atom names,
  segment identifiers, and weights are ignored.
- The extended format is recognized only from an exact uppercase `EXT` on the
  count line.
- The number and order of the atoms must match the PSF of the context that
  receives them.

## Quick Start

```{.py}
from pathlib import Path

import apocharmm as apo

with apo.CharmmCrd(Path("test/data/nacl_pair.cor")) as coordinates:
    assert coordinates.getNumAtoms() == 2
    assert coordinates.getCoordinates() == [
        [0.0, 0.0, 0.0],
        [2.82, 2.82, 2.82],
    ]
```

Run the example from the repository root. Construction reads and parses the
whole file before it returns, `getCoordinates()` returns a new nested list, and
the `with` block closes the reader at the end.

## Construction and Required State

The constructor accepts a `str`, `bytes`, `os.PathLike[str]`, or
`os.PathLike[bytes]` path, which must not be empty. It reads the complete file
into memory, skips consecutive nonempty title records beginning with `*` in
column one, and parses the atom count from the next line's first space-delimited
token. An exact uppercase `EXT` second token selects extended fixed-width
records; all other count lines select standard records. Counts from zero through
`INT_MAX` are accepted. The parser retains only X, Y, and Z in file-record order
and does not validate the file-name extension.

A [CharmmContext](@ref charmm_context) must already have a positive atom count
before coordinates are assigned. The coordinate count must exactly match the
context atom count. For a context created from a PSF and parameters, the PSF
establishes that count. Coordinates may be assigned before or after valid box
dimensions; final context initialization occurs when all required context and
force-manager state is available.

## Data and Units

Coordinates are in angstroms. `getNumAtoms()` returns the atom count, and
`getCoordinates()` returns a nested list with one `[x, y, z]` row per atom in
increasing atom order. The rows are a copy, so changing them does not change
the reader.

There is no fourth coordinate component: the reader keeps only X, Y, and Z,
not the file's weighting column. `CharmmContext.setCoordinates()` copies the coordinates into the
context and keeps the charges the context already has from its PSF.

## Behavior and Limitations

CharmmCrd reads the entire file before parsing. It recognizes only an exact
uppercase `EXT` marker, uses fixed field positions, ignores all metadata and
trailing fields, and does not retain the source path. Malformed, out-of-range,
and non-finite coordinate fields are rejected.

`CharmmContext.setCoordinates()` copies the values, so the reader can be closed
or changed afterwards without affecting the context.

## Related Examples

Every example script reads its starting coordinates with `CharmmCrd`. The
shortest is [Energy Evaluation](@ref example_energy).

## Related Pages

- [CharmmContext](@ref charmm_context) copies coordinate input into the
  simulation state.
- [CharmmPsf](@ref charmm_psf) supplies the topology whose atom order and count
  must match the coordinate records.

## Reference

- Python: [apocharmm.CharmmCrd](@ref python_charmm_crd).
- The native `Coordinates` and `CharmmCrd` classes, the C ABI, and the
  implementation: [CharmmCrd and Coordinates Internals](@ref coordinates_internals).
