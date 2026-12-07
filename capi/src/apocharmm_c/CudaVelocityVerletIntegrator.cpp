// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/CudaVelocityVerletIntegrator.h"
#include "apocharmm_c/detail/CudaVelocityVerletIntegratorHandle.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/Validation.h"

#include <memory>

extern "C" apo_status apo_cuda_velocity_verlet_integrator_create(
    apo_cuda_velocity_verlet_integrator **out, const double time_step) {
  const char *function_name = "apo_cuda_velocity_verlet_integrator_create";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::prepare_output_pointer<
                                    apo_cuda_velocity_verlet_integrator>(
            out, function_name, "out"));

        std::unique_ptr<apo_cuda_velocity_verlet_integrator> handle(
            new apo_cuda_velocity_verlet_integrator());
        handle->object =
            std::make_shared<CudaVelocityVerletIntegrator>(time_step);
        handle->base.object = handle->object;

        *out = handle.release();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" void apo_cuda_velocity_verlet_integrator_destroy(
    apo_cuda_velocity_verlet_integrator *integrator) {
  const char *function_name = "apo_cuda_velocity_verlet_integrator_destroy";
  apocharmm_c::guard_destroy(
      [integrator](void) -> void {
        delete integrator;
        return;
      },
      function_name);
  return;
}

extern "C" apo_status apo_cuda_velocity_verlet_integrator_as_cuda_integrator(
    apo_cuda_integrator **out,
    apo_cuda_velocity_verlet_integrator *integrator) {
  const char *function_name =
      "apo_cuda_velocity_verlet_integrator_as_cuda_integrator";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::prepare_output_pointer<apo_cuda_integrator>(
                out, function_name, "out"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_velocity_verlet_integrator>(
            integrator, function_name, "CudaVelocityVerletIntegrator"));

        *out = &integrator->base;

        return APO_STATUS_OK;
      },
      function_name);
}
