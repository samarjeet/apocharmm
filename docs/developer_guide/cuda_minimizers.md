# CUDA Minimizers Internals {#cuda_minimizers_internals}

[TOC]

This page covers the native minimizer classes, the C ABI handles, ownership,
errors, and the implementation. The methods, their settings and output, and
Python usage are described on the [CUDA Minimizers](@ref cuda_minimizers) page.

## Native C++ Usage

The native equivalent of the Python Quick Start is:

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

[CudaMinimizer](@ref CudaMinimizer) provides the shared context, settings,
energy evaluation, energy tables, and output stream;
[setCharmmContext()](@ref CudaMinimizer::setCharmmContext) can be called once,
and [minimize()](@ref CudaMinimizer::minimize) takes the maximum number of
cycles.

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

## Data

The minimizer moves the double-precision context coordinates and refreshes
their single-precision copy before every evaluation.

The wall-time getters `getMinimizationWallTime()` and
`getTotalMinimizationWallTime()` exist in the native, C ABI, and Python APIs.

For `setOutputFile()`, an empty native path, a `NULL` C string, or Python
`None` selects standard output again.

## Errors

### Native C++

Failures use [ApoCharmmError](@ref ApoCharmmError):

- `ApoCharmmErrorCode::InvalidArgument` reports invalid settings, a null or
  second context, a non-positive cycle count, and a context whose atoms are all
  fixed.
- `ApoCharmmErrorCode::NotInitialized` reports a missing context or a missing
  or uninitialized force manager.
- `ApoCharmmErrorCode::NotImplemented` reports a composite force manager.
- `ApoCharmmErrorCode::Runtime` reports SHAKE that does not converge within
  501 sweeps, an ABNR second-derivative matrix that cannot be diagonalized, an
  output file that cannot be opened, and a failed write.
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
single-precision copy and the neighbor list afterward. Before `minimizeImpl()`
runs, it calls `CharmmContext::markCoordinatesVelocitiesChanged()`, so an
integrator attached to the same context starts its next run from the final
coordinates, also after a minimization that fails partway.

The gradient norm uses a deterministic two-pass block reduction, so repeated
minimizations of the same system give the same numbers.

ABNR stores its points, gradients, and difference vectors on the device, one
record per atom for each of the seven points and five differences, and
computes its dot products with the same kind of reduction. The reduced matrix
is at most 5 x 5 and is diagonalized on the host by Householder reduction and
implicit QL iterations. That solver keeps the operation order of CHARMM's
`EIGRS`, and the step-size factors are the single-precision values that
CHARMM's build multiplies by, so these steps follow CHARMM's arithmetic.

The native tests are in `test/unittests/unittest-cudaMinimizer.cpp`, the C ABI
tests in `test/unittests/unittest-capiCudaMinimizer.cpp`, and the Python tests
in `test/pytest/python_api_cuda_minimizer.py`. The end-to-end example is
`examples/minimization.py`.

## Reference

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

### Related subsystems

- [ApoCharmmError Internals](@ref apocharmm_error_internals) documents native
  error categories, C ABI status mapping, and Python exception behavior.
