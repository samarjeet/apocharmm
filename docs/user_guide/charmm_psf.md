# CharmmPsf {#charmm_psf}

[TOC]

## Purpose

`apocharmm.CharmmPsf` reads a CHARMM Protein Structure File (PSF): the atom
metadata (segment and residue identifiers, residue names, atom names and types,
charges, and masses) and the bonded topology. A
[CharmmContext](@ref charmm_context) or [ForceManager](@ref force_manager) is
built from a PSF and a [CharmmParameters](@ref charmm_parameters) set; the
parameters hold the force constants and Lennard-Jones parameters, and the
context holds coordinates, velocities, and the box.

From Python you can read the topology counts, the per-atom metadata, the total
charge and mass, and the file name. The bond, angle, dihedral, connectivity,
water, residue-interval, and group arrays are used internally but not exposed.

## Restrictions

- The supported sections must appear in a fixed order (listed under
  Construction and Required State). Donor and acceptor contents are ignored, and
  so are the sections between ACCEPTOR and CROSS-TERM.
- A change of the numeric residue identifier is the only residue boundary, and
  bonded components are assumed to occupy contiguous atom intervals.
- Water is recognized only as consecutive atoms of types `OT`, `HT`, `HT`.
- Lone pairs are not supported: an atom record whose IMOVE field is `-1` is
  rejected.
- Segment identifiers, residue names, atom names, and atom types longer than
  eight characters are truncated in Python.

## Quick Start

```{.py}
from pathlib import Path

import apocharmm as apo

with apo.CharmmPsf(Path("test/data/nacl_pair.psf")) as psf:
    assert psf.getNumAtoms() == 2
    assert psf.getSegmentIdentifiers() == ["NACL", "NACL"]
    assert psf.getCharges() == [1.0, -1.0]
    assert psf.getNetCharge() == 0.0
```

Construction parses the file before returning. The returned lists are
independent copies, and the `with` block closes the PSF at the end.

## Construction and Required State

The constructor requires a non-empty path and reads the complete file into
memory. It searches for the following sections in this order:

1. TITLE;
2. ATOM;
3. BOND;
4. ANGLE;
5. DIHEDRAL;
6. IMPROPER;
7. DONOR;
8. ACCEPTOR;
9. CROSS-TERM.

Donor and acceptor record contents are skipped. Sections between ACCEPTOR and
CROSS-TERM are ignored. The parser does not validate the file-name extension or
require a particular PSF header spelling before the first supported section.

Section counts are parsed as unsigned values. ATOM, BOND, ANGLE, DIHEDRAL,
IMPROPER, and CROSS-TERM counts must fit in `int`. Empty topology sections are
accepted. Every ATOM record must contain at least eight whitespace-separated
tokens. The parser stores atom metadata according to record order and does not
use the first atom-serial token to reorder records.

Charges and masses must be fully parseable finite floating-point values.
Residue identifiers must fit in `int`. No physical range is enforced for
charge, mass, or residue identifiers.

Bond, angle, proper-dihedral, improper-dihedral, and cross-term atom numbers
must be in the one-based file range `[1, num_atoms]`, and all of them are
converted to zero-based indices.

The path may be a `str`, `bytes`, `os.PathLike[str]`, or `os.PathLike[bytes]`.

## Data and Units

Every per-atom list has `getNumAtoms()` elements in PSF ATOM-record order:

- `getSegmentIdentifiers()`, `getResidueNames()`, `getAtomNames()`, and
  `getAtomTypes()` return strings;
- `getResidueIdentifiers()` returns integer labels;
- `getCharges()` returns charges in elementary-charge units;
- `getMasses()` returns masses in atomic mass units.

`getNetCharge()` and `getTotalMass()` return the sums of the charges and the
masses. `getNumBonds()`, `getNumAngles()`, `getNumDihedrals()`,
`getNumImpropers()`, and `getNumCrossTerms()` return the topology counts, and
`getFileName()` the path the PSF was read from.

The optional ninth field of an atom record (IMOVE) fixes atoms: a positive value
fixes the atom and zero leaves it free. A record without the field is free. A
negative value is rejected: `-1` marks a lone pair, which apoCHARMM does not
support. [CharmmContext](@ref charmm_context) starts from these flags.

PSF parsing requires finite charge and mass values but performs no positivity or
other physical-range validation.

## Behavior and Limitations

The Python text getters decode each fixed eight-byte field as UTF-8 and
remove leading and trailing whitespace, so longer native strings appear
truncated.

`getFileName()` reads the path through a fixed 1024-byte buffer. Paths
requiring more than 1024 encoded bytes fail, non-UTF-8 path bytes cannot be
decoded, and trailing spaces in a path are removed.

Python path values are converted with `os.fsencode`. Embedded null bytes are not
rejected before construction; only the prefix before the first null byte is
used.

## Related Examples

Every example script reads a PSF. The shortest is
[Energy Evaluation](@ref example_energy).

## Related Pages

- [CharmmParameters](@ref charmm_parameters) uses the PSF atom types and
  topology while packing bonded and Lennard-Jones data.
- [ForceManager](@ref force_manager) and [CharmmContext](@ref charmm_context)
  are built from a PSF; the context imports its charges, masses, and fixed
  atoms.

## Reference

- Python: [apocharmm.CharmmPsf](@ref python_charmm_psf).
- The native class, its topology records, the C ABI, and the implementation:
  [CharmmPSF Internals](@ref charmm_psf_internals).
