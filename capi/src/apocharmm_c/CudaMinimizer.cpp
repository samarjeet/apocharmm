// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/CudaMinimizer.h"
#include "apocharmm_c/detail/CharmmContextHandle.h"
#include "apocharmm_c/detail/CudaMinimizerHandle.h"
#include "apocharmm_c/detail/EnumConversion.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/Validation.h"

#include <filesystem>

extern "C" apo_status
apo_cuda_minimizer_set_charmm_context(apo_cuda_minimizer *minimizer,
                                      apo_charmm_context *context) {
  const char *function_name = "apo_cuda_minimizer_set_charmm_context";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_charmm_context>(
                context, function_name, "CharmmContext"));

        minimizer->object->setCharmmContext(context->object);
        minimizer->context = context->object;

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_set_step_size(apo_cuda_minimizer *minimizer,
                                 const double step_size) {
  const char *function_name = "apo_cuda_minimizer_set_step_size";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        minimizer->object->setStepSize(step_size);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_set_print_frequency(apo_cuda_minimizer *minimizer,
                                       const int print_frequency) {
  const char *function_name = "apo_cuda_minimizer_set_print_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        minimizer->object->setPrintFrequency(print_frequency);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_set_energy_tolerance(apo_cuda_minimizer *minimizer,
                                        const double tolerance) {
  const char *function_name = "apo_cuda_minimizer_set_energy_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        minimizer->object->setEnergyTolerance(tolerance);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_set_gradient_tolerance(apo_cuda_minimizer *minimizer,
                                          const double tolerance) {
  const char *function_name = "apo_cuda_minimizer_set_gradient_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        minimizer->object->setGradientTolerance(tolerance);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_set_step_tolerance(apo_cuda_minimizer *minimizer,
                                      const double tolerance) {
  const char *function_name = "apo_cuda_minimizer_set_step_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        minimizer->object->setStepTolerance(tolerance);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_set_output_file(apo_cuda_minimizer *minimizer,
                                   const char *path) {
  const char *function_name = "apo_cuda_minimizer_set_output_file";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        // A NULL path selects standard output.
        if (path == nullptr) {
          minimizer->object->setOutputFile(std::filesystem::path());
          return APO_STATUS_OK;
        }

        if (path[0] == '\0')
          return apocharmm_c::invalid_argument(function_name, "path is empty");

        minimizer->object->setOutputFile(std::filesystem::path(path));

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_get_step_size(double *step_size,
                                 const apo_cuda_minimizer *minimizer) {
  const char *function_name = "apo_cuda_minimizer_get_step_size";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            step_size, function_name, "step_size"));

        *step_size = minimizer->object->getStepSize();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_get_print_frequency(int *print_frequency,
                                       const apo_cuda_minimizer *minimizer) {
  const char *function_name = "apo_cuda_minimizer_get_print_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<int>(
            print_frequency, function_name, "print_frequency"));

        *print_frequency = minimizer->object->getPrintFrequency();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_get_energy_tolerance(double *tolerance,
                                        const apo_cuda_minimizer *minimizer) {
  const char *function_name = "apo_cuda_minimizer_get_energy_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            tolerance, function_name, "tolerance"));

        *tolerance = minimizer->object->getEnergyTolerance();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_get_gradient_tolerance(double *tolerance,
                                          const apo_cuda_minimizer *minimizer) {
  const char *function_name = "apo_cuda_minimizer_get_gradient_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            tolerance, function_name, "tolerance"));

        *tolerance = minimizer->object->getGradientTolerance();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_get_step_tolerance(double *tolerance,
                                      const apo_cuda_minimizer *minimizer) {
  const char *function_name = "apo_cuda_minimizer_get_step_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            tolerance, function_name, "tolerance"));

        *tolerance = minimizer->object->getStepTolerance();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_minimizer_get_minimization_wall_time(
    double *wall_time, const apo_cuda_minimizer *minimizer) {
  const char *function_name = "apo_cuda_minimizer_get_minimization_wall_time";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            wall_time, function_name, "wall_time"));

        *wall_time = minimizer->object->getMinimizationWallTime();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_minimizer_get_total_minimization_wall_time(
    double *wall_time, const apo_cuda_minimizer *minimizer) {
  const char *function_name =
      "apo_cuda_minimizer_get_total_minimization_wall_time";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            wall_time, function_name, "wall_time"));

        *wall_time = minimizer->object->getTotalMinimizationWallTime();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_minimizer_minimize(apo_minimization_exit_reason *exit_reason,
                            apo_cuda_minimizer *minimizer,
                            const int num_steps) {
  const char *function_name = "apo_cuda_minimizer_minimize";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_minimizer>(
                minimizer, function_name, "CudaMinimizer"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<apo_minimization_exit_reason>(
                exit_reason, function_name, "exit_reason"));

        const MinimizationExitReason reason =
            minimizer->object->minimize(num_steps);

        return apocharmm_c::from_minimization_exit_reason(exit_reason, reason,
                                                          function_name);
      },
      function_name);
}
