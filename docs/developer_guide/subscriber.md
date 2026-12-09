# Subscriber Internals {#subscriber_internals}

[TOC]

This page covers the native subscriber classes, the C ABI handles, ownership,
errors, and the implementation. The writers, their schedule and file formats,
and Python usage are described on the [Subscriber](@ref subscriber) page.

## Native C++ Usage

The equivalent direct C++ workflow uses shared ownership because native
subscription obtains a shared self-reference from the integrator.

```cpp
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "CudaNoseHooverIntegrator.h"
#include "DcdSubscriber.h"

#include <filesystem>
#include <memory>
#include <vector>

int main() {
  const std::filesystem::path prmPath = "toppar/toppar_water_ions.str";
  const std::filesystem::path psfPath = "test/data/nacl_pair.psf";
  const std::filesystem::path crdPath = "test/data/nacl_pair.cor";

  const auto prm = std::make_shared<CharmmParameters>(prmPath);
  const auto psf = std::make_shared<CharmmPSF>(psfPath);
  const auto crd = std::make_shared<CharmmCrd>(crdPath);

  const auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(std::vector<double>{50.0, 50.0, 50.0});
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->assignVelocitiesAtTemperature(300.0);

  const auto integrator =
      std::make_shared<CudaNoseHooverIntegrator>(0.001);
  integrator->setReferenceTemperature(300.0);
  integrator->setThermostatMass(300.0);
  integrator->useLegacyTemperature(false);
  integrator->setRemoveCenterOfMassFrequency(1000);
  integrator->setCharmmContext(ctx);

  const auto dcd = std::make_shared<DcdSubscriber>("trajectory.dcd", 2);
  integrator->subscribe(dcd);
  integrator->propagate(4);
  integrator->unsubscribe(dcd);

  return 0;
}
```

[DcdSubscriber](@ref DcdSubscriber), [RestartSubscriber](@ref RestartSubscriber),
and [DynaSubscriber](@ref DynaSubscriber) derive from
[Subscriber](@ref Subscriber). All three reporters are available through C++,
the C ABI, and Python. The native XYZ writer also defaults to a reporting
interval of 10 steps, and other native subscribers default to 1000.

## Construction and Required State

A concrete file-writing subscriber validates its positive report frequency,
copies its `std::filesystem::path`, checks the nonempty parent component with
`std::filesystem::exists()`, and creates or truncates the output during
construction. [DcdSubscriber](@ref DcdSubscriber) opens binary output, while
[RestartSubscriber](@ref RestartSubscriber) and
[DynaSubscriber](@ref DynaSubscriber) use text output.

For restart import or export, select the context's crystal type with
[setCrystalType()](@ref CharmmContext::setCrystalType); natively the accepted
types are `CRYSTAL::CUBIC`, `CRYSTAL::TETRAGONAL`, and `CRYSTAL::ORTHORHOMBIC`.

Native `CudaIntegrator::subscribe()` requires the integrator itself to be owned
by `std::shared_ptr`. It calls `Subscriber::setCharmmContext()` with the
integrator's current context, then `Subscriber::setIntegrator()`, then appends
the subscriber to its list. Set the integrator context first. Subscribing while
that context is null can succeed, and a later context setter does not update the
already attached subscriber.

[DcdSubscriber](@ref DcdSubscriber) requires a live binary stream, a context
with a positive atom count, exactly three positive box lengths, and a valid
single-precision coordinate/charge device container.
[RestartSubscriber](@ref RestartSubscriber) additionally requires the subscriber
and integrator to retain the same context.

A subscriber also declares whether its updates read the energies or the
pressure of the step they follow, through
[needsEnergies()](@ref Subscriber::needsEnergies) and
[needsPressure()](@ref Subscriber::needsPressure). Apart from the steps that
its pressure frequency selects and the Langevin piston's pressure in every
step and at every run start that has none, an integrator computes the pressure
only in the steps that such a subscriber reports, and the energies in those
steps and in the one or two steps before each, whose energies the reported
corrections use.
[DynaSubscriber](@ref DynaSubscriber) needs both, while
[DcdSubscriber](@ref DcdSubscriber) and
[RestartSubscriber](@ref RestartSubscriber) need neither. A custom subscriber
that reads the energies or the pressure overrides the matching method.

## Ownership and Lifetime

At the native layer, an integrator retains every subscribed object through
`std::shared_ptr<Subscriber>`. The subscriber retains the context and integrator
through shared pointers. This produces the following strong ownership graph:

```text
CudaIntegrator -> Subscriber -> CudaIntegrator
                       |
                       +------> CharmmContext
```

`CudaIntegrator::unsubscribe()` erases the integrator-to-subscriber edge, but it
does not clear the subscriber's context or integrator pointers. Unsubscribe
before releasing final owners. The retained backlinks also mean that the same
native subscriber cannot currently be resubscribed through the normal
attachment path.

The public C ABI owns concrete handles such as
[apo_dcd_subscriber](@ref apo_dcd_subscriber),
[apo_restart_subscriber](@ref apo_restart_subscriber), and
[apo_dyna_subscriber](@ref apo_dyna_subscriber). Each concrete handle
embeds an [apo_subscriber](@ref apo_subscriber) base view. Conversion returns a
borrowed pointer into that concrete allocation; it is not a separately owned
handle and has no destroy function. Destroying the concrete C handle invalidates
the base pointer even when a native integrator continues to retain the
underlying C++ object. Keep the concrete handle alive until after C ABI
unsubscription.

Python `DcdSubscriber`, `RestartSubscriber`, and `DynaSubscriber` wrappers own
their concrete C handles and store the borrowed base pointer. A Python
`CudaIntegrator` appends a successfully subscribed wrapper to its
`_subscribers` list, preserving the C handle and base-view lifetime.
`unsubscribe()` removes that retained Python reference after native removal.
Closing a subscriber clears its borrowed base view, so close only after
unsubscription.

The subsystem performs no internal host-thread locking. Serialize propagation,
updates, frequency changes, attachment, unsubscription, stream operations, and
destruction involving shared objects.

## Data

Native `getTimeStep()` values use picoseconds, like the constructor time steps.

The native integrator announces each request through
`onPropagationStart(startStep, numSteps)`; DCD owns the output plan and can
update its duration even when a request produces no new frame. Without a
propagation announcement, manual snapshots record the observed span from the
first snapshot. Natively, `DcdSubscriber::openFile()` reopens the file and
clears the run origin, so it also starts a new run at the next propagation.

The shared reader `apo::ReadRestartFile` returns a `RestartSnapshot` that
retains every record of the supported layout except CHARMM's own random-number
fields, including the statistics apoCHARMM does not use, so a file can be
inspected or carried forward without reparsing.

## Errors

C++ constructors and base mutators use [ApoCharmmError](@ref ApoCharmmError).
Empty paths, nonexistent checked parent paths, and nonpositive frequencies
(negative ones for the restart writer) use
`ApoCharmmErrorCode::InvalidArgument`. Missing required update state uses
`ApoCharmmErrorCode::NotInitialized`. Unsupported restart-integrator types use
`ApoCharmmErrorCode::NotImplemented`. File open/write and state-consistency
failures use `ApoCharmmErrorCode::Runtime`. CUDA transfers, kernels, and
synchronization failures use `ApoCharmmErrorCode::Cuda`.

C ABI status functions clear the calling thread's previous diagnostic at entry.
Native error categories map to the matching `APO_STATUS_*` value. Unexpected
standard or nonstandard exceptions map to `APO_STATUS_RUNTIME_ERROR`. On
failure, copy [apo_last_error](@ref apo_last_error) immediately on the same
thread; its pointer is borrowed and changes after the next diagnostic-changing
call on that thread. Concrete destroy functions are void, accept `NULL`, and do
not normally clear a previous diagnostic.

Python configures each status-returning function with a shared error callback.
Every nonzero status raises `ApoCharmmError` containing the numeric status,
symbolic status name, operation context, and copied native diagnostic. Python
also raises `TypeError` for wrapper/type or `ctypes` conversion failures,
`ValueError` for values outside a signed 32-bit C `int`, and `RuntimeError` for
closed wrappers or impossible successful-null-handle results.

A propagation failure is not transactional at any interface. The integrator
increments its completed-step count after each concrete step returns and before
reporting. The latest request length is independent metadata. A start hook can
update planned output metadata before a later hook or step fails; completed
dynamics, changed host/device state, and written bytes remain observable.

## Important Behavior and Limitations

- DCD coordinate output copies coordinates to the host on the legacy default
  stream and synchronizes that stream. Restart output performs device-to-host
  transfers that call `cudaDeviceSynchronize()` on the current device. Neither
  uses a subscriber-specific CUDA stream.
- `Subscriber::setFilePath()` changes only the stored logical path. It does not
  reopen the stream. Mutable `getFilePath()` access bypasses all validation.
- A `DynaSubscriber` constructed without a path writes its blocks to
  `std::cout`. The C ABI selects this with a `NULL` path and Python with
  `path=None`.

## Developer Architecture

The native public layer begins at [Subscriber](@ref Subscriber). Its extension
point is the pure virtual `update()` method. A concrete reporter normally
delegates path, stream, frequency, context, and integrator storage to the base
and adds only the format-specific state required to write one update. Override
`openFile()` only when the format requires non-default stream flags or format
state reset, as [DcdSubscriber](@ref DcdSubscriber) does for binary output.

The scheduling collaborator is `CudaIntegrator`. It stores the subscribers in
`m_Subscribers`, in callback order: subscription appends to it, unsubscription
erases from it, and `reportIfNeeded()` reads each subscriber's
`getReportFrequency()` and invokes `update()` when the subscriber is due.
`getSubscribers()` returns a const alias. A future reorganization should define
explicit backlink clearing and resubscription semantics.

The native implementation layer under `src/` performs DCD and restart format
generation and CUDA transfers. DCD writes header, unit-cell, and coordinate
records directly to `std::fstream`. Restart assembles one monolithic
CHARMM-style file and reads integrator-specific containers through dynamic
casts. DYNA blocks are written by `apo::WriteEnergyTable()`, which the
context's energy table also uses.

The C ABI exposes only the base operations, DCD writer, restart writer, DYNA
writer, and the integrator attachment/propagation operations. Private handle
structs store a concrete `std::shared_ptr` and an embedded base struct that
shares the same native owner. C functions validate handles, translate
exceptions with `apo_c::guard`, and never expose the private C++ layout
as a stable public contract.

The Python layer mirrors that mapping. Concrete wrappers own their C handles,
base methods operate on borrowed embedded views, and the integrator retains
Python wrappers to preserve those views. Status translation is centralized in
`configure_status_function()` rather than duplicated by subscriber wrappers.

Host/device data flow is explicit. DCD copies `CudaContainer<float4>` device
coordinates to host before splitting components. Restart copies each required
context or integrator container to host before text formatting. These transfers
are blocking at the device level.

The error boundary is layered. Public C++ contracts name native categories.
`apo_c::guard` maps those categories and captures diagnostics. Python
`errcheck` immediately copies the thread-local C diagnostic into an owned
exception string. Destroy functions use a separate non-throwing boundary because
they cannot return status.

Relevant tests are registered in `test/unittests/CMakeLists.txt`. Native
coverage is concentrated in `unittest-subscriber.cpp`,
`unittest-dcdSubscriber.cpp`, `unittest-restartSubscriber.cpp`,
`unittest-dynaSubscriber.cpp`, and `unittest-cudaIntegrator.cpp`. Direct C ABI
coverage uses the corresponding `unittest-capi*.cpp` files. Python coverage
uses the subscriber, DCD-subscriber, restart-subscriber, DYNA-subscriber, and
CUDA-integrator pytest modules. `examples/dyna_subscriber.py` runs the Python
DYNA writer end to end.

## Reference

C++:

- [Subscriber](@ref Subscriber)
- [DcdSubscriber](@ref DcdSubscriber)
- [RestartSubscriber](@ref RestartSubscriber)
- [DynaSubscriber](@ref DynaSubscriber)

C ABI:

- [apo_subscriber](@ref apo_subscriber)
- [apo_subscriber_set_report_frequency](@ref apo_subscriber_set_report_frequency)
- [apo_subscriber_get_report_frequency](@ref apo_subscriber_get_report_frequency)
- [apo_dcd_subscriber](@ref apo_dcd_subscriber)
- [apo_dcd_subscriber_create](@ref apo_dcd_subscriber_create)
- [apo_dcd_subscriber_create_with_report_frequency](@ref apo_dcd_subscriber_create_with_report_frequency)
- [apo_dcd_subscriber_destroy](@ref apo_dcd_subscriber_destroy)
- [apo_dcd_subscriber_as_subscriber](@ref apo_dcd_subscriber_as_subscriber)
- [apo_restart_subscriber](@ref apo_restart_subscriber)
- [apo_restart_subscriber_create](@ref apo_restart_subscriber_create)
- [apo_restart_subscriber_create_with_report_frequency](@ref apo_restart_subscriber_create_with_report_frequency)
- [apo_restart_subscriber_destroy](@ref apo_restart_subscriber_destroy)
- [apo_restart_subscriber_as_subscriber](@ref apo_restart_subscriber_as_subscriber)
- [apo_dyna_subscriber](@ref apo_dyna_subscriber)
- [apo_dyna_subscriber_create](@ref apo_dyna_subscriber_create)
- [apo_dyna_subscriber_create_with_report_frequency](@ref apo_dyna_subscriber_create_with_report_frequency)
- [apo_dyna_subscriber_destroy](@ref apo_dyna_subscriber_destroy)
- [apo_dyna_subscriber_as_subscriber](@ref apo_dyna_subscriber_as_subscriber)

Related subsystems:

- [CudaContainer](@ref cuda_container) defines the explicit device-to-host
  transfers and synchronization used by output writers.
- [ApoCharmmError Internals](@ref apocharmm_error_internals) defines native
  errors, C ABI diagnostics, and Python error translation.
