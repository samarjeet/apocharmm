# Coding Conventions {#coding_conventions}

[TOC]

These conventions keep the native library, the C ABI, and the Python package
consistent with each other. They apply to new code and to the code that a
change touches. Some older code predates them; reordering or renaming a whole
existing class is a change of its own.

## Changes Across the Layers

A change to a public interface is made in every layer that exposes it: the
native class, the C ABI function that wraps it, and the Python method that
calls the C ABI. A native-only feature is documented on the subsystem's
internals page.

Tests go into the component's existing test files and reuse their helpers.
For `CharmmContext` these are `test/unittests/unittest-charmmContext.cpp` for
the native class, `test/unittests/unittest-capiCharmmContext.cpp` for the C
ABI, and `test/pytest/python_api_charmm_context.py` for the Python wrapper.
Native tests use Catch2's basic macros (`TEST_CASE`, `SECTION`, the `REQUIRE`
and `CHECK` families, and `Approx`), without generators, templated test cases,
fixtures, or matchers, so that they stay simple and portable.

## Dependencies and Helpers

apoCHARMM depends on the CUDA toolkit, the C++ standard library, and the Python
standard library; the native tests use the Catch2 header in
`test/unittests/catch.hpp`. Do not add a library or a module, including a
standard-library module that a file does not already import, unless there is
no reasonable alternative: every dependency brings a version that can drift.

Use the existing helper functions, and add a new helper only when at least two
places call it. Keep the number of structs small, each with a job that one
sentence states. When a list will grow, such as the rows of the timer report,
make it one table and one loop, and write the recipe for adding an entry next
to the table, as `ROWS` in `src/TimerProfile.cpp` does.

## Naming

Classes and free functions use `PascalCase` (`GetApoCharmmErrorCodeName()`),
methods `camelCase`, and data members the prefix `m_` followed by `PascalCase`
(`m_DeviceDataDirty`). New kernels end in `Kernel` (`Shake2Kernel`). The C ABI
names handle types `apo_<object>` and functions `apo_<object>_<operation>` in
snake case, and enumerators and status values start with `APO_`. A Python
module is named after its class in snake case (`harmonic_restraint_force.py`);
Python classes and methods keep the C++ names (`setForceConstant()`), except
that `CharmmPSF` is `CharmmPsf` in Python, and Python parameters use snake case
(`force_constant`).

Integrator code gives the same quantity the same name everywhere:
`coordsCharges` for the double-precision coordinates with the charge in `w`,
`xyzq` for their single-precision copy, `velMass` for the velocities with the
inverse mass in `w`, `forces` and `forceStride` for a force array and its
stride, and `index` for `blockIdx.x * blockDim.x + threadIdx.x`. A value from
the step before carries the suffix `Old` (`m_CoordsDeltaOld`), and a predicted
value the suffix `Predicted` (`m_CoordsDeltaPredicted`). Device pointers are
taken where they are used, as `container.getDeviceArray().data()`, rather than
kept in local variables that a resize or a swap of the container would leave
stale.

## Order of Arguments and Members

Arguments that a function modifies come before the arguments it only reads,
and a size or a stride follows the last array it describes. Other scalars
follow the arrays and their sizes. The rule holds for kernels, device and host
functions, and methods alike; `Shake2Kernel` shows the layout:

```cpp
Shake2Kernel(double4 *coords, const double4 *coordsRef, const int4 *shakeAtoms,
             const float4 *shakeParams, const int numShakes)
```

A class lists its constructors and destructor first, then its setters, then its
getters, and then the methods that do the work; the data members come last.
Getters of stored state precede the getters that compute a value.
`CudaNoseHooverIntegrator` is the model, and its `.cu` file keeps the same
order, with each kernel just before its first caller. The C ABI headers and the
Python wrappers follow the same order: creation and destruction, setters,
getters, and the remaining operations. Class-level `using` aliases go directly
under the class head, after any `static_assert`, in an explicit `private:`
section.

## Precision

Templated force code has an accumulation type `AT` and an arithmetic type `CT`.
`CT` is the representation of the force arithmetic, including each term's
energy value, which is converted to double before it is summed. Every energy
sum, block reduction, atomic addition, and stored energy is double, while the
reductions that the force itself needs, such as a center of mass or a reaction
coordinate, stay in `CT`. Configuration values are kept in double precision on
the host and converted to `CT` when a kernel reads them. The bond kernel in
`src/CudaBondedForce.cu` is the reference: it adds each term's energy as

```cpp
epot += (double)(fij * db);
```

and sums the block with the double-precision `reduce_energy()`.

## Host and Device Data

A value that only host code reads is stored in a `std::array` or a
`std::vector`, and an array that a kernel reads in a `CudaContainer`. Never put
host-only data in a `CudaContainer`: assigning one copies the data to the
device and synchronizes the device. A setter changes the host copy and sets
`m_DeviceDataDirty`, and a private `syncDeviceData()`, called from
`initialize()` and `calcForce()`, uploads the changed arrays once before the
next calculation. The four restraints share this layout, and a new force copies
it.

Type helpers that both host and device code use, such as `CudaVectorType`, go
in `include/cuda_utils.h`; `include/gpu_utils.h` holds device-only code.

## Documentation

Every public declaration has a Doxygen comment in its header. The
documentation build reads the native headers, the C ABI headers, and the
Python modules, but not the `.cu` and `.cpp` sources, so a declaration, its
definition, and its `@param` names must agree. A native header whose name a C
ABI header shares, such as `include/CudaIntegrator.h`, cannot carry a `@file`
block, so a global enumeration that needs documenting goes in its own uniquely
named header, as `PBC` does in `include/PBC.h`.

Comments and documentation explain behavior on their own terms. Name CHARMM
where apoCHARMM reproduces one of its formats or where a choice would look
arbitrary without the reason. User Guide pages are written for Python users;
the native interface, the C ABI, ownership, and error categories go on the
subsystem's internals page. Examples and documentation build a system with
`CharmmContext(psf, parameters)` and get its force manager with
`getForceManager()`, and they set the periodic boundary condition and the
nonbonded settings before the box, which completes the set-up.

## Python

Every function and method has complete parameter and return type hints,
written with built-in generics (`list[float]`), `collections.abc` types
(`Sequence[float]`), and `X | None` unions. The examples follow the same rule,
for example `def main(argc: int, argv: list[str]) -> int:`. Wrappers check and
convert their arguments before the C call, raise `TypeError` or `ValueError`
for problems that Python can detect, and leave the rest to the native status,
which the shared status check turns into `ApoCharmmError`.

## CHARMM Parity

apoCHARMM follows CHARMM wherever CHARMM's behavior is known: defaults, units,
step-size rules, evaluation order, and output formats. CHARMM's source, not
only its documentation, settles what that behavior is. A deliberate difference
is documented on the subsystem's page, with the setting that restores CHARMM's
behavior when there is one; for example, `useLegacyTemperature(true)` returns
the reported temperature to CHARMM's on-step estimator.
