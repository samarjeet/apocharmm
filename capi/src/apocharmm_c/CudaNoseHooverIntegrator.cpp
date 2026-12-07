// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/CudaNoseHooverIntegrator.h"
#include "apocharmm_c/detail/CudaNoseHooverIntegratorHandle.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/SubscriberHandle.h"
#include "apocharmm_c/detail/Validation.h"

#include <memory>

extern "C" apo_status
apo_cuda_nose_hoover_integrator_create(apo_cuda_nose_hoover_integrator **out,
                                       const double time_step) {
  const char *function_name = "apo_cuda_nose_hoover_integrator_create";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::prepare_output_pointer<
                apo_cuda_nose_hoover_integrator>(out, function_name, "out"));

        std::unique_ptr<apo_cuda_nose_hoover_integrator> handle(
            new apo_cuda_nose_hoover_integrator());
        handle->object = std::make_shared<CudaNoseHooverIntegrator>(time_step);
        handle->base.object = handle->object;

        *out = handle.release();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" void apo_cuda_nose_hoover_integrator_destroy(
    apo_cuda_nose_hoover_integrator *integrator) {
  const char *function_name = "apo_cuda_nose_hoover_integrator_destroy";
  apocharmm_c::guard_destroy(
      [integrator](void) -> void {
        delete integrator;
        return;
      },
      function_name);
  return;
}

extern "C" apo_status apo_cuda_nose_hoover_integrator_set_thermostat_mass(
    apo_cuda_nose_hoover_integrator *integrator, const double mass) {
  const char *function_name =
      "apo_cuda_nose_hoover_integrator_set_thermostat_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_nose_hoover_integrator>(
                integrator, function_name, "CudaNoseHooverIntegrator"));

        integrator->object->setThermostatMass(mass);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_nose_hoover_integrator_get_thermostat_mass(
    double *mass, const apo_cuda_nose_hoover_integrator *integrator) {
  const char *function_name =
      "apo_cuda_nose_hoover_integrator_get_thermostat_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_nose_hoover_integrator>(
                integrator, function_name, "CudaNoseHooverIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<double>(mass, function_name, "mass"));

        *mass = integrator->object->getThermostatMass()[0];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_nose_hoover_integrator_get_thermostat_position(
    double *position, const apo_cuda_nose_hoover_integrator *integrator) {
  const char *function_name =
      "apo_cuda_nose_hoover_integrator_get_thermostat_position";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_nose_hoover_integrator>(
                integrator, function_name, "CudaNoseHooverIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            position, function_name, "position"));

        *position = integrator->object->getThermostatPosition()[0];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_nose_hoover_integrator_get_crystal_total_energy(
    double *energy, const apo_cuda_nose_hoover_integrator *integrator) {
  const char *function_name =
      "apo_cuda_nose_hoover_integrator_get_crystal_total_energy";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_nose_hoover_integrator>(
                integrator, function_name, "CudaNoseHooverIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            energy, function_name, "energy"));

        *energy = integrator->object->getCrystalTotalEnergy();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_nose_hoover_integrator_get_crystal_potential_energy(
    double *energy, const apo_cuda_nose_hoover_integrator *integrator) {
  const char *function_name =
      "apo_cuda_nose_hoover_integrator_get_crystal_potential_energy";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_nose_hoover_integrator>(
                integrator, function_name, "CudaNoseHooverIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            energy, function_name, "energy"));

        *energy = integrator->object->getCrystalPotentialEnergy();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_nose_hoover_integrator_estimate_thermostat_mass(
    double *mass, const apo_cuda_nose_hoover_integrator *integrator) {
  const char *function_name =
      "apo_cuda_nose_hoover_integrator_estimate_thermostat_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_nose_hoover_integrator>(
                integrator, function_name, "CudaNoseHooverIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<double>(mass, function_name, "mass"));

        *mass = integrator->object->estimateThermostatMass();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_nose_hoover_integrator_as_cuda_integrator(
    apo_cuda_integrator **out, apo_cuda_nose_hoover_integrator *integrator) {
  const char *function_name =
      "apo_cuda_nose_hoover_integrator_as_cuda_integrator";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::prepare_output_pointer<apo_cuda_integrator>(
                out, function_name, "out"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_nose_hoover_integrator>(
                integrator, function_name, "CudaNoseHooverIntegrator"));

        *out = &integrator->base;

        return APO_STATUS_OK;
      },
      function_name);
}
