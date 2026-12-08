# Minimization {#example_minimization}

`examples/minimization.py` minimizes the water box by steepest descent and then
by the adopted basis Newton-Raphson method (ABNR), with one water held fixed,
and writes the minimized coordinates to a CHARMM coordinate file.

## Running the Script

```text
python3 examples/minimization.py
```

## The Script

@include minimization.py

## What to Look For

- Holonomic constraints are on, so the waters stay rigid in both
  minimizations.
- `AtomSelector.select()` picks the water nearest the box center with a
  selection expression, and `setFixedAtoms()` fixes its atoms in place.
- Steepest descent prints its `STEEPD>` messages, a `MINI` energy table every
  10 cycles, and a final `STPD` table. With its tolerances at their default of
  zero, it runs all 50 cycles. The script then prints why it stopped, as the
  name of a `MinimizationExitReason`.
- ABNR continues from the steepest-descent result with its `ABNER>` messages,
  `MINI` tables, and a final `ABNR` table. It runs up to 100 cycles and stops
  early once the RMS gradient is at most 0.1 kilocalories per mole per
  angstrom.
- `writeCoordinates()` writes the minimized coordinates to
  `tmp_minimization.crd` as an extended CHARMM coordinate card.

## Related Pages

- [CUDA Minimizers](@ref cuda_minimizers) describes both minimizers and their
  output.
- [Atom Selection and Atom References](@ref atom_selection) describes the
  selection expressions.
- [CharmmContext](@ref charmm_context) describes fixed atoms and the
  coordinate card.
