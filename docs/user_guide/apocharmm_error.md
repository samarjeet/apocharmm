# ApoCharmmError {#apocharmm_error}

[TOC]

## Purpose

When an apoCHARMM call fails in native code, Python raises
`apocharmm.ApoCharmmError`. The exception carries the status category, the
operation that failed, and the native message, so a script can report the
failure or react to one category. `ApoCharmmError` is also a `RuntimeError`, so
either class catches it.

Checks that the Python package makes before it calls into the library raise the
usual Python exceptions instead, such as `TypeError` or `ValueError`.

## Quick Start

Python callers normally catch the top-level `apocharmm.ApoCharmmError`. This
complete example deliberately supplies an empty parameter-file sequence so the
current API produces a verified invalid-argument error:

```{.py}
import apocharmm as apo

try:
    apo.CharmmParameters([])
except apo.ApoCharmmError as error:
    print(error.status_name)
    print(error.context)
    print(error.native_diagnostic)
```

The three lines are:

```text
APO_STATUS_INVALID_ARGUMENT
CharmmParameters construction
apo_charmm_parameters_create_from_files: paths must contain at least one parameter file
```

## Status Names

`status_name` is one of the following names. The top-level package also exports
each one as an integer constant, which `status` holds.

- `APO_STATUS_INVALID_ARGUMENT`: an argument, size, or value was rejected.
- `APO_STATUS_RUNTIME_ERROR`: an uncategorized runtime failure.
- `APO_STATUS_CUDA_ERROR`: a CUDA operation failed.
- `APO_STATUS_NOT_INITIALIZED`: required state has not been set up yet.
- `APO_STATUS_NOT_IMPLEMENTED`: the operation is recognized but not
  implemented.

`APO_STATUS_OK` means success and never appears in an exception.

## Behavior and Limitations

- `status` keeps an unknown numeric status as it is, and `status_name` is then
  `APO_STATUS_UNKNOWN`.
- `context` names the Python operation. `native_diagnostic` is the native
  message, and an empty one reads `Unknown apoCHARMM C API error`. Bytes that
  are not valid UTF-8 are decoded with the Unicode replacement character.
- `message`, which is also `str(error)`, combines the context, the status name,
  the numeric status, and the native message. It normalizes CRLF and lone
  carriage returns to line feeds; `native_diagnostic` keeps the original text.
- `native_diagnostic` starts with the name of the C function that failed and
  `: `. When the failure comes from a native exception, the rest is the
  exception's text: two newline characters, the apoCHARMM ASCII banner, the
  category, the human message, the source path, the source line, and the
  source function. A check that the C layer makes itself, like the one in the
  Quick Start, gives a single line without the banner.
- The fields are ordinary Python strings and integers, so they stay valid after
  later apoCHARMM calls.
- Warnings raise nothing and do not stop a run. apoCHARMM prints each one to
  standard output as a banner: an empty line, `***** apoCHARMM WARNING *****`,
  the message, the source file, line and function that reported it, and a
  closing row of asterisks.

## Related Pages

- [CharmmParameters](@ref charmm_parameters) supplies the minimal Python failure
  example above.
- [CharmmContext](@ref charmm_context) and [ForceManager](@ref force_manager)
  report state and runtime failures through this exception.
- The [CUDA Integrators](@ref cuda_integrators) use the same error boundary for
  integration failures.

## Reference

- Python: [apocharmm.ApoCharmmError](@ref python_apocharmm_error_class).
- How the native categories, the C statuses, and the Python exception fit
  together: [ApoCharmmError Internals](@ref apocharmm_error_internals).
