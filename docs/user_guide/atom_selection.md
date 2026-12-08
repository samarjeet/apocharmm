# Atom Selection and Atom References {#atom_selection}

[TOC]

## Purpose

`apocharmm.AtomSelector` evaluates CHARMM-style text expressions against one
[CharmmPsf](@ref charmm_psf) and returns one of two deliberately different
result types:

- `AtomSelection` is a set of zero or more zero-based atom indices, for
  restraints and other operations that take an arbitrary set of atoms.
- `AtomReference` is exactly one atom of one particular PSF, for operations
  that need a single atom, such as the endpoints of a distance restraint.

`select()` produces an `AtomSelection`, and `selectAtom()` requires the
expression to select exactly one atom and produces an `AtomReference`.

Neither result contains coordinates, forces, energies, charges, masses, or
other physical state.

## Restrictions

- `selectAtom()` fails unless exactly one atom matches. There is no conversion
  from an `AtomSelection` to an `AtomReference`.
- An `AtomReference` belongs to the PSF object it was made from: two
  `CharmmPsf` objects read from the same file are different topologies.
- Write expressions in ASCII and avoid embedded null characters (see Behavior
  and Limitations).

## Quick Start

```{.py}
import apocharmm as apo

psf = apo.CharmmPsf("test/data/nacl_pair.psf")
selector = apo.AtomSelector(psf)

all_atoms = selector.select("all")
chloride = selector.selectAtom("bynu 2")
constructed = apo.AtomReference(psf, 1)

assert all_atoms.getNumSelected() == psf.getNumAtoms()
assert chloride.getAtomIndex() == 1
assert chloride == constructed
```

`select()` accepts zero, one, or many matches. `selectAtom()` reports an
invalid-argument error unless the result contains exactly one atom. Direct
`AtomReference` construction uses a zero-based Python index; `BYNU` expression
values remain CHARMM-style one-based atom numbers.

`AtomReference` is the endpoint type of
[DistanceRestraintForce](@ref distance_restraint_force). Scripts normally
obtain exact-one endpoints with `selectAtom()` and pass the references directly
to `DistanceRestraintForce.addRestraint()`. The force uses only the atom
indices, not the topology the references belong to.

## Construction and Required State

`AtomSelector(psf)` requires a live `CharmmPsf`. A PSF read from a file has the
metadata and derived tables that selection uses.

`AtomReference(psf, atom_index)` constructs a reference directly. It requires
an actual `CharmmPsf` and an `int` index in `[0, atom_count)`; `bool` is
rejected, and so are integers outside the signed C `int` range.

Each selection expression must be complete. Parentheses must balance, binary
operators require selections on both sides, prefix operators require a following
selection, and field tokens require their documented values.

## Set-Valued and Exact-One Results

`select()` evaluates an expression and returns its complete `AtomSelection`,
including an empty result. The result is independent of the selector and does
not remember which PSF produced it. `getNumAtoms()` returns the PSF atom count,
`getNumSelected()` the number of selected atoms, `getAtomIndices()` the selected
zero-based indices, and `contains(index)` whether an atom is selected.

`selectAtom()` evaluates the expression the same way, checks that exactly one
atom matches, and returns an `AtomReference` to it on the selector's PSF. Zero
matches and multiple matches both fail with a diagnostic of the form:

```text
Atom selection must match exactly one atom; observed N
```

There is intentionally no conversion from an arbitrary `AtomSelection` to an
`AtomReference`. `AtomSelection` retains only an atom count and the selected
atoms, not the topology identity an `AtomReference` needs. An equal atom count
or a single selected atom cannot establish which PSF defines that index.

## Topology Identity and Equality

An `AtomReference` identifies an atom by the pair:

```text
(native CharmmPSF object identity, zero-based atom index)
```

Topology identity is pointer identity of the retained native `CharmmPSF`
object. It is not path equality, parsed-content equality, atom-count equality,
or value equality of PSF fields. Parsing the same file twice creates two native
PSF objects and therefore two different topologies.

`hasSameTopology()` compares only the topology identity. Equality (`==` and
`!=`) compares both topology identity and the stored index. No ordering is
defined, comparing with an unrelated Python type returns `NotImplemented`, and
references are not hashable.

## Data and Units

Atom counts, selected counts, atom numbers, atom indices, token positions, and
selection bits are dimensionless.

Selection-result and reference indices are zero-based. `BYNU` expression
values are the exception: they use CHARMM-style one-based atom numbers and are
converted to zero-based result indices.

The supported primary forms are case-insensitive:

| Form | PSF field or meaning |
| --- | --- |
| `ALL` | Every atom. |
| `NONE` | No atoms. |
| `TYPE value` | PSF atom name. |
| `CHEM value` | PSF atom type. |
| `SEGI value` | Segment identifier. |
| `RESI value` | Residue identifier formatted as a decimal integer. |
| `RESN value` | Residue name. |
| `BYNU value` | One-based atom number. |
| `ATOM segi resi type` | Intersection of the three supplied fields. |

The tokenizer accepts the longer conventional spellings represented by their
first four characters, such as `CHEMICAL`, `SEGID`, `RESID`, `RESNAME`, and
`BYNUM`. Prefer the canonical spellings above because the current first-four-
character classification also accepts some unintended suffixes.

A single field value supports case-insensitive wildcard matching:

| Wildcard | Meaning |
| --- | --- |
| `*` | Zero or more arbitrary bytes. |
| `#` | Zero or more decimal digits. |
| `%` | Exactly one arbitrary byte. |
| `+` | Exactly one decimal digit. |

`first:last` creates an inclusive range. Reversed endpoints are normalized.
`BYNU` requires integer endpoints, clamps them to the valid one-based atom
range, and converts the result to zero-based indices. Other ranges use numeric
comparison when both endpoints and the PSF field value are complete integers;
otherwise they use case-insensitive lexicographic comparison. Wildcards are not
expanded inside range endpoints.

The binary operators are `.AND.` and `.OR.`. `.AND.` has higher precedence;
operators of equal precedence associate left to right. Parentheses override
precedence. Prefix operators are:

- `.NOT.`, which complements across the complete PSF atom range;
- `.BYRES.`, which replaces each selected atom with its complete residue;
- `.BYGROUP.`, which replaces each selected atom with its complete PSF group;
- `.BONDED.`, which replaces selected atoms with the union of their direct 1-2
  neighbors. Original atoms remain selected only if the connectivity table lists
  them as neighbors.

The selectors encode a `str` expression as UTF-8, so error positions in
diagnostics are UTF-8 byte offsets rather than Python character indices.

## Behavior and Limitations

Every selector call scans PSF fields to construct primitive selections and
rebuilds atom-to-residue and atom-to-group lookup arrays. Residue and group
ranges are therefore validated even when the expression does not use
`.BYRES.` or `.BYGROUP.`. No parsed-expression or result cache is retained.
`selectAtom()` has the same selection cost.

`AtomSelection` is query-only in Python. `AtomSelection` and `AtomReference`
remain valid after their selector or source PSF is closed.

The selectors currently permit embedded null characters in a `str`; only the
prefix before the first null byte is parsed. Avoid embedded null characters.

Expressions larger than `INT_MAX` bytes cannot retain reliable diagnostic
positions. The selection language is byte-oriented and should be written with
ASCII keywords, operators, and field patterns.

## Related Examples

- [Minimization](@ref example_minimization) selects one water by segment and
  residue and fixes it.
- [DYNA Energy Output](@ref example_dyna_subscriber) selects one oxygen for a
  harmonic restraint.
- [Harmonic Positional Restraints](@ref example_cons_harm) selects every atom.
- [Distance Restraints](@ref example_distance_restraint) builds its endpoints
  with `selectAtom()`.
- [Geometric Restraints](@ref example_geometric_restraint) passes both an
  `AtomSelection` and an `AtomReference` to restraint terms.

## Related Pages

- [CharmmPsf](@ref charmm_psf) supplies the atom metadata, residue and group
  intervals, and bonded connectivity, and defines the topology identity of a
  reference.
- [HarmonicRestraintForce](@ref harmonic_restraint_force) takes an
  `AtomSelection` to choose the restrained atoms.
- [HarmonicCenterOfMassRestraintForce](@ref harmonic_center_of_mass_restraint_force)
  takes a nonempty `AtomSelection` to define its restrained center.
- [GeometricRestraintForce](@ref geometric_restraint_force) takes an
  `AtomSelection` or an `AtomReference` for each plane, cylinder, or sphere
  term.
- [DistanceRestraintForce](@ref distance_restraint_force) takes
  `AtomReference` endpoints.

## Reference

- Python: [apocharmm.AtomSelector](@ref python_atom_selector),
  [apocharmm.AtomSelection](@ref python_atom_selection), and
  [apocharmm.AtomReference](@ref python_atom_reference).
- The native tokenizer, parser, and result types, the C ABI, and errors:
  [Atom Selection Internals](@ref atom_selection_internals).
