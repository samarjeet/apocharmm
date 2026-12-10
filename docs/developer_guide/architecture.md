# Architecture {#architecture}

[TOC]

apoCHARMM has three layers, each built on the one below it:

1. The native library, written in C++ and CUDA. Its headers are in `include/`
   and its sources in `src/`, and CMake builds it as `apoCHARMMlib`. The
   [C++ API](@ref cpp_api) indexes its classes.
2. The C ABI, a C interface over the native library. Its public headers are in
   `capi/include/apocharmm_c/`, the private definitions of its handles in
   `capi/private_include/apocharmm_c/detail/`, and its sources in
   `capi/src/apocharmm_c/`. CMake builds it as `libapocharmm_c.so`. The
   [C ABI](@ref c_abi) page indexes it.
3. The Python package `apocharmm` in `python/apocharmm/`, which calls the C ABI
   through `ctypes`. The [Python API](@ref python_api) indexes it.

## Native Library

A simulation is built from a few objects:

- [CharmmParameters](@ref charmm_parameters_internals),
  [CharmmPSF](@ref charmm_psf_internals), and
  [CharmmCrd](@ref coordinates_internals) read CHARMM's parameter, topology,
  and coordinate files into host memory.
- [CharmmContext](@ref charmm_context_internals) holds the molecular state:
  coordinates and charges, velocities and inverse masses, the box, the fixed
  atoms, and the holonomic-constraint setting. It owns a
  [ForceManager](@ref force_manager_internals).
- The force manager owns the bonded, direct-space, and reciprocal-space forces
  and the forces subscribed to it, such as the restraints, and adds up their
  energies, forces, and virials.
- An integrator from the [CudaIntegrator](@ref cuda_integrators_internals)
  family or a [minimizer](@ref cuda_minimizers_internals) attaches to a context
  and moves its atoms. [Subscribers](@ref subscriber_internals) attach to an
  integrator and write output while it propagates.
- [Timer and TimerProfile](@ref timer_internals) measure the run, and
  [ApoCharmmError](@ref apocharmm_error_internals) carries native failures.

Device arrays live in [CudaContainer](@ref cuda_container) objects, which pair
a host copy with a device copy that are synchronized explicitly; the device
memory itself is a [DeviceVector](@ref device_vector). Every force accumulates
its contribution into its own fixed-point `Force<long long int>` array, and the
force manager adds them into a double-precision aggregate. Integrators and
subscribed forces each own a private CUDA stream, and the force manager orders
and synchronizes the streams of the forces subscribed to it.

CUDA work runs on the calling thread's current device. Kernel launch limits
come from a table of every visible GPU's properties that `src/cuda_utils.cu`
reads once, at the first query; the launch helpers in `include/cuda_utils.h`
look up the current device's entry, so a force manager also works without a
context.

## C ABI

Every native object is reached through an opaque handle: a private struct that
owns the native object, usually through a `std::shared_ptr`. A function that
creates a handle writes it to its first argument and leaves `NULL` there on
failure, and the matching `_destroy` function accepts `NULL` and never throws. A
handle for a derived class embeds a base view, which its `_as_` function lends
out; a view has no destroy function and is valid only while its concrete handle
lives.

Every status-returning function runs its body inside `apo_c::guard()`, declared
in `capi/private_include/apocharmm_c/detail/ErrorInternal.h`. The guard clears
the calling thread's diagnostic, maps an `ApoCharmmErrorCode` to the matching
`apo_status`, maps any other exception to `APO_STATUS_RUNTIME_ERROR` (or
`APO_STATUS_INVALID_ARGUMENT` for `std::invalid_argument`), and keeps every
exception from crossing the C boundary. [apo_last_error()](@ref apo_last_error)
returns the message of the calling thread's last failure.

Subscription functions copy the native owner of the subscribed object, so
destroying a C handle does not unsubscribe the object it identifies.

## Python Package

`python/apocharmm/_lib.py` loads `libapocharmm_c.so` from the path in
`APOCHARMM_LIBRARY_PATH` the first time a wrapper needs it, and turns on the
timer report. Each module declares the `ctypes` prototypes of its C functions
the first time they are used, and `configure_status_function()` in
`python/apocharmm/error.py` attaches the shared status check, which raises
`ApoCharmmError` for every nonzero status.

Every wrapper that owns a C handle derives from `_ApoObject` in
`python/apocharmm/_base.py`, and `close()`, `destroy()`, and the end of a `with`
block release the handle. A wrapper keeps the Python objects that its handle
depends on alive: a force manager keeps its subscribed restraints, and an
integrator its context and its subscribers. Wrappers check and convert their
arguments in Python before the C call and raise `TypeError` or `ValueError` for
problems that Python can detect.

## Making a Change

An interface change is made in all three layers, with tests in each layer's
existing test file, as [Coding Conventions](@ref coding_conventions) describes.
Header comments document the native and C ABI declarations, and Python
docstrings the wrappers; the documentation build reads those files directly.
The subsystem's [User Guide](@ref user_guide) page describes its Python use,
and its internals page in this guide describes the native interface, the C
ABI, ownership, errors, and the implementation.

The documentation is built with
`cmake -S . -B build -DAPOCHARMM_ENABLE_DOCUMENTATION=ON` and
`cmake --build build --target docs`. Warnings fail the build. A new page is
added to the explicit page list in `docs/CMakeLists.txt` and to exactly one
parent page with `@subpage`.
