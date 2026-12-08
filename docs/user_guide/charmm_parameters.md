# CharmmParameters {#charmm_parameters}

[TOC]

## Purpose

`apocharmm.CharmmParameters` reads the bonded and Lennard-Jones parameters from
CHARMM parameter (`.prm`) and stream (`.str`) files. A
[CharmmContext](@ref charmm_context) or [ForceManager](@ref force_manager)
combines them with a [CharmmPsf](@ref charmm_psf) when it sets up its forces.
The object holds force-field parameters only; topology, charges, masses, and
connectivity come from the PSF, and coordinates from the context.

## Restrictions

- CMAP grids must have 24 points per torsion, the size of the CHARMM protein
  maps, while CHARMM accepts any size. CMAP torsions have no wildcard matching
  and must be listed in the parameter file's order.
- `ATOMS` and `HBOND` sections are ignored.
- Duplicate precedence differs by section (see Construction and Required
  State); do not assume every later file overrides every earlier record.
- Impropers with a nonzero equilibrium angle `psi0` are not evaluated with the
  harmonic improper form, and explicit 1-4 NBFIX values (`emin14`, `rmin14`)
  are not used. Both are known implementation defects.
- All files are read at construction. There is no Python call to merge another
  file into an existing parameter set.

## Quick Start

The constructor accepts one path or an ordered `list` or `tuple` of paths:

```{.py}
import apocharmm as apo

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/waterbox.psf")
context = apo.CharmmContext(psf, parameters)
context.setBoxDimensions([50.0, 50.0, 50.0])
```

The context keeps the parameter data it needs for its force setup.
Coordinates must still be supplied before an energy or dynamics operation that
requires them.

## Construction and Required State

The constructor parses the files immediately, in the supplied order. Each path
may be a `str`, `bytes`, `os.PathLike[str]`, or `os.PathLike[bytes]`.

Paths must be non-empty. File-name extensions are not validated. A path whose
uppercase spelling contains `TOPPAR` is
treated as a stream-style topology/parameter file: parsing first searches for a
line containing both `READ` and `PARA`, then starts processing the following
parameter block. Other paths are processed from the beginning of the file.

During parsing, `!` comments are removed, tabs are converted to spaces, leading
and trailing whitespace is removed, and record text is converted to uppercase.
Lines beginning with `*` are skipped. The following sections are recognized:

| Section                        | Current behavior                                                                |
| ------------------------------ | ------------------------------------------------------------------------------- |
| `BONDS`                        | Parses four-token harmonic bond records.                                        |
| `ANGLES`                       | Parses five-token angle records or seven-token angle plus Urey-Bradley records. |
| `DIHEDRALS`                    | Parses seven-token proper-dihedral Fourier records.                             |
| Headings beginning with `IMPR` | Parses seven-token harmonic improper records.                                   |
| `CMAP`                         | Parses nine-token headers, each followed by a 24 x 24 grid of energies.         |
| `NONBONDED`                    | Parses four-token regular or seven-token regular plus 1-4 records.              |
| `NBFIX`                        | Parses four-token regular or six-token regular plus 1-4 pair overrides.         |
| `ATOMS`, `HBOND`               | Recognized but ignored.                                                         |

Supported data-record layouts are:

* `BONDS`: `[type1, type2, kb, b0]`.
* `ANGLES`: `[type1, type2, type3, kTheta, theta0_degrees]`, optionally
  followed by `[kub, s0]`.
* `DIHEDRALS`: `[type1, type2, type3, type4, kChi, n, delta_degrees]`.
* `IMPR*`: `[type1, type2, type3, type4, kPsi, ignored_multiplicity,
  psi0_degrees]`.
* `CMAP`: `[type1, type2, type3, type4, type5, type6, type7, type8, 24]`,
  followed by 576 energies in kcal mol^-1 on as many lines as needed. Phi, the
  first torsion, is the outer loop and psi the inner loop, both from -180
  degrees in 15-degree steps.
* `NONBONDED`: `[type, ignored, epsilon, Rmin/2]`, optionally followed by
  `[ignored_1_4, epsilon14, Rmin/2_14]`.
* `NBFIX`: `[type1, type2, emin, Rmin]`, optionally followed by
  `[emin14, Rmin14]`.

The ignored numeric fields are still parsed and must be valid finite numbers.

Duplicate handling is section-specific:

* BOND, ANGLE, Urey-Bradley, IMPROPER, and NBFIX maps keep the first value for a
  canonical key.
* DIHEDRALS records append every Fourier term under the key in file-read order.
* CMAP records replace an earlier map for the same key, as with CHARMM's
  flexible parameter reader. CMAP keys keep the listed atom-type order, so,
  unlike a proper dihedral, a reversed torsion does not match.
* Regular NONBONDED values replace earlier values for the atom type. Explicit
  1-4 values are replaced only by a later record that also contains 1-4 fields.

No physical-range validation is performed for parsed force constants,
distances, phases, or multiplicities. Numeric fields must nevertheless be
finite, fully parseable, and representable by the destination native type.
Construction also does not require that any supported parameter record be
loaded; a readable non-TOPPAR file containing no recognized records succeeds
with an empty parameter set.

## Data and Units

The parameter files use these units:

- bond and Urey-Bradley force constants in kcal mol^-1 angstrom^-2, and their
  equilibrium distances in angstroms;
- angle force constants in kcal mol^-1 radian^-2, with equilibrium angles given
  in degrees;
- proper-dihedral amplitudes in kcal mol^-1, with dimensionless integer
  multiplicities and phases in degrees;
- improper force constants in kcal mol^-1 radian^-2, with phases in degrees;
- CMAP grid energies in kcal mol^-1;
- Lennard-Jones well depths in kcal mol^-1 and `Rmin/2` in angstroms, and NBFIX
  well depths in kcal mol^-1 with pair minimum-energy distances in angstroms.

Bond and angle lookups treat the outer atom types as interchangeable.
Proper-dihedral lookup first attempts an exact match, then
`X-middle-middle-X`. Improper lookup first attempts an exact match, then
`outer-X-X-outer`. Missing Urey-Bradley records are allowed, and terms with
`abs(kub) <= 0.01` are left out. A PSF that needs a bond, angle,
proper-dihedral, or improper parameter the files do not provide fails when the
forces are set up.

Lennard-Jones pairs without NBFIX use `epsilon_pair = sqrt(epsilon_i *
epsilon_j)`, and `Rmin_pair` is the sum of the two per-type `Rmin/2` values.
The 1-4 pairs use the explicit per-type 1-4 values where available.

## Behavior and Limitations

* The parser normalizes record text to uppercase but preserves constructor path
  strings exactly as supplied. File-name extensions are not checked, and a
  readable file with no recognized records can produce an empty parameter set.
* Python paths containing embedded null bytes are not rejected; only the prefix
  before the first null byte is used.
* The improper defect: the stored form of an improper term puts `psi0` where
  the force kernel expects a periodicity, so a nonzero `psi0` does not select
  the harmonic improper form.
* The 1-4 NBFIX defect: the 1-4 Lennard-Jones table uses the regular NBFIX
  `emin` and `rmin` values even when explicit `emin14` and `rmin14` values were
  read.

## Related Examples

Every example script reads parameters. The
[Distance Restraints](@ref example_distance_restraint) example uses the
CHARMM36m protein parameters; the others use the water and ion parameters.

## Related Pages

* [CharmmPsf](@ref charmm_psf) supplies the atom types and bonded topology the
  parameters are matched to.
* [ForceManager](@ref force_manager) and [CharmmContext](@ref charmm_context)
  use the parameters to set up their forces.

## Reference

- Python: [apocharmm.CharmmParameters](@ref python_charmm_parameters).
- The native class, its packed bonded and Lennard-Jones tables, the C ABI, and
  the implementation: [CharmmParameters Internals](@ref charmm_parameters_internals).
