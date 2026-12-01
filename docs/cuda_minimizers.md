# CUDA Minimizers {#cuda_minimizers}

## Purpose

The CUDA-minimizer subsystem lowers the potential energy of a
[CharmmContext](@ref CharmmContext) by moving its coordinates, as CHARMM's
`MINI` command does. [CudaMinimizer](@ref CudaMinimizer) provides what the
methods share: the context, the settings, the energy evaluation, the CHARMM
energy tables, and the output stream.
[CudaSteepestDescentMinimizer](@ref CudaSteepestDescentMinimizer) is CHARMM's
steepest descent, `MINI SD`, and [CudaABNRMinimizer](@ref CudaABNRMinimizer)
is CHARMM's adopted basis Newton-Raphson method, `MINI ABNR`.

Each method ports CHARMM's routine with its step-size rules, convergence tests,
defaults, and printed text, so a minimization can be compared line by line with
CHARMM output.

## Quick Start

The following Python example minimizes a small system by steepest descent:

```{.py}
import apocharmm as apo

parameters = apo.CharmmParameters("toppar/toppar_water_ions.str")
psf = apo.CharmmPsf("test/data/nacl_pair.psf")
coordinates = apo.CharmmCrd("test/data/nacl_pair.cor")

context = apo.CharmmContext(psf, parameters)
context.setBoxDimensions([50.0, 50.0, 50.0])
context.setCoordinates(coordinates)

minimizer = apo.CudaSteepestDescentMinimizer()
minimizer.setCharmmContext(context)
reason = minimizer.minimize(100)

print(reason)
context.writeCoordinates("nacl_pair_minimized.crd")
```

The minimization runs at most 100 cycles from CHARMM's initial step of 0.02
angstroms. It prints a `MINI` table every 10 cycles and a final `STPD` table to
standard output. `minimize()` returns why it stopped, here
`MinimizationExitReason.STEP_LIMIT`. The context then holds the coordinates of
the lowest energy found, which `writeCoordinates()` saves as a CHARMM
coordinate card. `apo.CudaABNRMinimizer()` is used the same way; a common
CHARMM protocol runs a few steepest-descent cycles before ABNR.

The corresponding native workflow is:

```cpp
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "CudaSteepestDescentMinimizer.h"

#include <filesystem>
#include <memory>

int main() {
  const std::filesystem::path prmPath = "toppar/toppar_water_ions.str";
  const std::filesystem::path psfPath = "test/data/nacl_pair.psf";
  const std::filesystem::path crdPath = "test/data/nacl_pair.cor";

  auto parameters = std::make_shared<CharmmParameters>(prmPath);
  auto psf = std::make_shared<CharmmPSF>(psfPath);
  auto coordinates = std::make_shared<CharmmCrd>(crdPath);

  auto context = std::make_shared<CharmmContext>(psf, parameters);
  context->setBoxDimensions({50.0, 50.0, 50.0});
  context->setCoordinates(coordinates);

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(context);
  const MinimizationExitReason reason = minimizer.minimize(100);

  context->writeCoordinates("nacl_pair_minimized.crd");

  return (reason == MinimizationExitReason::STEP_LIMIT) ? 0 : 1;
}
```

Repository-relative `test/data` paths are suitable for repository tests and
examples. Applications should supply their own topology, parameter, and
coordinate paths.

## Construction and Required State

The constructors take no arguments and set CHARMM's defaults:

- The step size is 0.02 angstroms, CHARMM's `STEP`.
- A `MINI` table is written every 10 cycles, CHARMM's `NPRINT`.
- The energy, gradient, and step tolerances are zero, CHARMM's `TOLENR`,
  `TOLGRD`, and `TOLSTP`, so only the cycle count stops a minimization.

The setters check their values: the step size must be finite and positive, the
print frequency non-negative, and the tolerances finite and non-negative. The
settings can change between minimizations.

[setCharmmContext()](@ref CudaMinimizer::setCharmmContext) can be called once.
A minimization needs a context with an initialized, non-composite
[ForceManager](@ref ForceManager) and at least one free atom.
[minimize()](@ref CudaMinimizer::minimize) takes the maximum number of cycles,
CHARMM's `NSTEP`, which must be positive.

Each call reads the context's holonomic-constraint setting and fixed atoms
anew, so both can change between calls. Unlike the integrators, the minimizers
accept a partly fixed water and a SHAKE group with both fixed and free
hydrogens (see [CharmmContext](@ref charmm_context)), because their SHAKE
iterations weight each atom on its own, as CHARMM's do.

## Ownership and Lifetime

A native minimizer retains its context with a `std::shared_ptr` and owns one
CUDA stream, its work arrays, and its output file stream. Its destructor is
non-throwing.

The C ABI concrete handle owns a shared native minimizer and embeds an
`apo_cuda_minimizer` base view.
`apo_cuda_steepest_descent_minimizer_as_cuda_minimizer()` returns a borrowed
pointer to that view; it has no destroy function and becomes invalid when the
concrete handle is destroyed.
`apo_cuda_minimizer_set_charmm_context()` retains the shared native context, so
the source context handle can be destroyed afterward.

Each Python concrete wrapper owns its concrete C handle, stores the borrowed
base view, and retains the attached Python context. `close()` destroys the
handle, invalidates the views, and releases the context.

Native, C ABI, and Python objects provide no locking. Do not overlap
minimization, mutation, or destruction involving the same minimizer or context
from multiple host threads.

## Data and Units

Step sizes and the step tolerance are in angstroms, the energy tolerance is in
kilocalories per mole, and the gradient tolerance and the RMS gradient are in
kilocalories per mole per angstrom. The minimizer moves the double-precision
context coordinates and refreshes their single-precision copy before every
evaluation. The RMS gradient, CHARMM's `GRMS`, is taken over the three
components of every free atom after the force components along the constraints
have been removed.

## Output

The output has CHARMM's layout. With a nonzero print frequency, steepest
descent writes:

1. Two blank lines, ` STEEPD> An energy minimization has been requested.`, and
   the `NSTEP`, `NPRINT`, `STEP`, `TOLFUN`, `TOLGRD`, and `TOLSTP` settings.
2. A `MINI` table at cycle 0 and every print-frequency cycles, with the header
   lines only at cycle 0. The step-size column shows the step that produced
   that cycle's coordinates.
3. The exit message, such as this one for the step limit:

```text
 STEEPD> Minimization exiting with number of steps limit (       100) exceeded.
```

Every minimization ends with the final `STPD` table: the cycle count, the last
evaluation, and the step size after its last update. A print frequency of
zero, or one larger than the number of cycles, leaves only that table.

ABNR writes the same parts with CHARMM's `ABNER>` request and messages. Its
settings block also lists the settings it keeps at CHARMM's defaults
(`EIGRNG`, `MINDIM`, `PSTRCT`, `STPLIM`, `STRICT`, `TOLITR`, and `FMEM`). Its
cycle-0 `MINI` table shows a step size of zero, and its final table is named
`ABNR`. When the step size is below ten times the step tolerance, ABNR raises
it and writes CHARMM's `ABNER2>` line about that, whatever the print
frequency.

The `Delta-E` column is the energy of the previous table that the minimizer
wrote minus the current energy, CHARMM's `EDIF`. It is zero before the first
table and, as in CHARMM, keeps its previous value when the energy has not
changed. The final table therefore repeats the `Delta-E` of the last `MINI`
table when the last cycle was printed.

The text goes to standard output, where CHARMM prints it, unless
`setOutputFile()` names a file. The call creates or truncates the file, and
every later minimization appends to it. An empty native path, a `NULL` C
string, or Python `None` selects standard output again.

## Errors

### Native C++

Failures use [ApoCharmmError](@ref ApoCharmmError):

- `ApoCharmmErrorCode::InvalidArgument` reports invalid settings, a null or
  second context, a non-positive cycle count, and a context whose atoms are all
  fixed.
- `ApoCharmmErrorCode::NotInitialized` reports a missing context or a missing
  or uninitialized force manager.
- `ApoCharmmErrorCode::NotImplemented` reports a composite force manager.
- `ApoCharmmErrorCode::Runtime` reports SHAKE that does not converge in 500
  iterations, CHARMM's `MXITER`, an ABNR second-derivative matrix that cannot
  be diagonalized, an output file that cannot be opened, and a failed write.
- `ApoCharmmErrorCode::Cuda` reports checked CUDA failures.

A minimization is not transactional. After a failure, the context can hold the
coordinates of a trial point.

### C ABI

Status-returning minimizer functions clear the calling thread's diagnostic at
entry and map native error codes to `apo_status` like the rest of the C ABI.
After a nonzero status, call [apo_last_error()](@ref apo_last_error)
immediately on the same thread. Getters and `apo_cuda_minimizer_minimize()`
write their outputs only on success. Destroy functions accept `NULL` and do not
throw.

### Python

The wrappers raise `TypeError` for a wrong argument type, including a `bool`
where an integer is expected, `ValueError` for an integer outside the C `int`
range, and `RuntimeError` for a closed wrapper. Nonzero C ABI statuses are
raised as [apocharmm.ApoCharmmError](@ref python_apocharmm_error_class).

## Important Behavior and Limitations

Every energy evaluation follows CHARMM's `EGRAD1`:

1. With holonomic constraints, the coordinates are put back on the constraints
   with CHARMM's SHAKE iterations without mass weighting. Water takes part with
   the same iterations, not SETTLE.
2. The neighbor list is rebuilt without imaging, because CHARMM turns image
   centering off while it minimizes.
3. The energy and forces are evaluated, and the forces on fixed atoms are
   zeroed.
4. With holonomic constraints, the force components along the constraints are
   removed, as CHARMM's `SHAKEF` does.

Each `minimize()` call first images the coordinates and rebuilds the neighbor
list once, like the list update of CHARMM's `MINI`, and rebuilds the list for
the final coordinates at the end.

CHARMM decides when to rebuild lists with its heuristic or `INBFRQ`.
apoCHARMM rebuilds the list before every evaluation, so every evaluation uses
a current list.

A context that initializes its own force manager, as `CharmmContext(psf,
parameters)` does, turns holonomic constraints on, so minimized water stays
rigid. Call `useHolonomicConstraints(false)` on the context before minimizing
to minimize without constraints.

Steepest descent leaves the context at the lowest energy it evaluated, while
its final table shows the last evaluation, as CHARMM's does.

ABNR accepts a trial point whose energy is at most 0.1 kcal/mol above the
current one, so it leaves the context at its current point, or at the last
trial point when that is lower. Its convergence tests accept equality, so a
zero tolerance stops on an exact tie. It can also stop with
`ITERATION_LIMIT`, after more than 100 evaluations without an accepted point,
and with `STEP_SIZE_UNDERFLOW`, when a steepest-descent step has zero length.
`MINDIM`, `EIGRNG`, `STPLIM`, `STRICT`, `TOLITR`, `FMEM`, and `PSTRCT` keep
CHARMM's defaults; with `PSTRCT` at zero, CHARMM's variable test never stops a
minimization.

Interactions between two fixed atoms are still computed (see
[CharmmContext](@ref charmm_context)), so energies differ from CHARMM's by a
constant when atoms are fixed; the forces on free atoms are the same.

There is no minimization trajectory, CHARMM's `IUNCRD`; use
`CharmmContext::writeCoordinates()` to save coordinates. Lattice minimization
(`LATT`), `NOCOORDS`, fluctuating charges, and CHARMM's time limit have no
counterpart.

The Python `minimize()` does not install the default `SIGINT` handler, so
Ctrl-C takes effect only after the native call returns.

## Related Subsystems

- [CharmmContext](@ref charmm_context) owns the coordinates, the fixed atoms,
  and the holonomic-constraint setting, and writes coordinate cards.
- [ForceManager](@ref force_manager) evaluates the energy and the forces.
- [CUDA Integrators](@ref cuda_integrators) propagate dynamics from the
  minimized coordinates.
- [ApoCharmmError](@ref apocharmm_error) documents native error categories,
  C ABI status mapping, and Python exception behavior.

## Developer Architecture

The native declarations are in:

```text
include/CudaMinimizer.h
include/CudaSteepestDescentMinimizer.h
include/CudaABNRMinimizer.h
include/MinimizationExitReason.h
```

The classes' implementations and CUDA kernels are in the correspondingly named
files under `src/`. The constraint kernels that minimization uses,
`handleUnweightedHolonomicConstraints()` and
`removeForceAlongHolonomicConstraints()`, are in
`src/CudaHolonomicConstraint.cu`. The C ABI is declared under
`capi/include/apocharmm_c/`, implemented under `capi/src/apocharmm_c/`, and
backed by private handle structs under
`capi/private_include/apocharmm_c/detail/`. The Python wrappers are
`python/apocharmm/cuda_minimizer.py`,
`python/apocharmm/cuda_steepest_descent_minimizer.py`, and
`python/apocharmm/cuda_abnr_minimizer.py`.

A new method derives from [CudaMinimizer](@ref CudaMinimizer) and implements
`minimizeImpl()`. It calls `evaluate()` once per energy evaluation with the
reference coordinates of the constraints, reads `m_Energy`, `m_GradientRms`,
and the projected gradient in the context's force array, writes its tables
with `writeEnergyTable()`, and leaves its final coordinates in the
double-precision context coordinates. The base class refreshes the
single-precision copy and the neighbor list afterward.

The gradient norm uses a deterministic two-pass block reduction, so repeated
minimizations of the same system give the same numbers.

ABNR stores CHARMM's `PARM`, `GRAD`, `WRK1`, and `WRK2` arrays on the device,
one record per atom for each of the seven points and five differences, and
computes its dot products with the same kind of reduction. The reduced matrix
is at most 5 x 5 and is diagonalized on the host by a port of CHARMM's
`EIGRS`. ABNER2's bare literal constants are single precision in CHARMM, and
the port multiplies by the same single-precision values.

The native tests are in `test/unittests/unittest-cudaMinimizer.cpp`, the C ABI
tests in `test/unittests/unittest-capiCudaMinimizer.cpp`, and the Python tests
in `test/pytest/python_api_cuda_minimizer.py`. The end-to-end example is
`example/minimization.py`.

## API Reference

### Native C++

- [CudaMinimizer](@ref CudaMinimizer)
- [CudaSteepestDescentMinimizer](@ref CudaSteepestDescentMinimizer)
- [CudaABNRMinimizer](@ref CudaABNRMinimizer)
- [MinimizationExitReason](@ref MinimizationExitReason)

### C ABI

- [apo_cuda_minimizer](@ref c_apo_cuda_minimizer)
- [apo_cuda_steepest_descent_minimizer](@ref c_apo_cuda_steepest_descent_minimizer)
- [apo_cuda_abnr_minimizer](@ref c_apo_cuda_abnr_minimizer)
- [apo_minimization_exit_reason](@ref apo_minimization_exit_reason)

### Python

- [apocharmm.CudaMinimizer](@ref python_cuda_minimizer)
- [apocharmm.CudaSteepestDescentMinimizer](@ref python_cuda_steepest_descent_minimizer)
- [apocharmm.CudaABNRMinimizer](@ref python_cuda_abnr_minimizer)
- [apocharmm.MinimizationExitReason](@ref python_minimization_exit_reason)
