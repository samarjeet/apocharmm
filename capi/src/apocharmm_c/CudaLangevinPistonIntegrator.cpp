// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/CudaLangevinPistonIntegrator.h"
#include "apocharmm_c/detail/CudaLangevinPistonIntegratorHandle.h"
#include "apocharmm_c/detail/EnumConversion.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/SubscriberHandle.h"
#include "apocharmm_c/detail/Validation.h"

#include <memory>
#include <vector>

extern "C" apo_status apo_cuda_langevin_piston_integrator_create(
    apo_cuda_langevin_piston_integrator **out, const double time_step) {
  const char *function_name = "apo_cuda_langevin_piston_integrator_create";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::prepare_output_pointer<
                                    apo_cuda_langevin_piston_integrator>(
            out, function_name, "out"));

        std::unique_ptr<apo_cuda_langevin_piston_integrator> handle(
            new apo_cuda_langevin_piston_integrator());
        handle->object =
            std::make_shared<CudaLangevinPistonIntegrator>(time_step);
        handle->base.object = handle->object;

        *out = handle.release();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" void apo_cuda_langevin_piston_integrator_destroy(
    apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name = "apo_cuda_langevin_piston_integrator_destroy";
  apocharmm_c::guard_destroy(
      [integrator](void) -> void {
        delete integrator;
        return;
      },
      function_name);
  return;
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_use_nose_hoover_thermostat(
    apo_cuda_langevin_piston_integrator *integrator, const bool flag) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_use_nose_hoover_thermostat";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        integrator->object->useNoseHooverThermostat(flag);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_set_thermostat_mass(
    apo_cuda_langevin_piston_integrator *integrator, const double mass) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_set_thermostat_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        integrator->object->setThermostatMass(mass);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_set_reference_pressure_tensor(
    apo_cuda_langevin_piston_integrator *integrator,
    const double *pressure_tensor, const size_t pressure_tensor_len) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_set_reference_pressure_tensor";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            pressure_tensor, function_name, "pressure_tensor"));

        if (pressure_tensor_len != 9) {
          return apocharmm_c::invalid_argument(
              function_name, "pressure_tensor must contain exactly 9 elements");
        }

        std::vector<double> reference_pressure(pressure_tensor,
                                               pressure_tensor + 9);

        integrator->object->setReferencePressureTensor(reference_pressure);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_use_constant_surface_tension(
    apo_cuda_langevin_piston_integrator *integrator, const bool flag) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_use_constant_surface_tension";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        integrator->object->useConstantSurfaceTension(flag);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_set_surface_tension(
    apo_cuda_langevin_piston_integrator *integrator,
    const double surface_tension) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_set_surface_tension";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        integrator->object->setSurfaceTension(surface_tension);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_set_num_surfaces(
    apo_cuda_langevin_piston_integrator *integrator, const int num_surfaces) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_set_num_surfaces";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        integrator->object->setNumSurfaces(num_surfaces);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_set_piston_mass(
    apo_cuda_langevin_piston_integrator *integrator, const double *mass,
    const size_t mass_len) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_set_piston_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<double>(mass, function_name, "mass"));

        if ((mass_len == 0) || (mass_len > 3)) {
          return apocharmm_c::invalid_argument(
              function_name, "mass must contain 1, 2, or 3 elements depending "
                             "on crystal type");
        }

        std::vector<double> piston_mass(mass, mass + mass_len);

        integrator->object->setPistonMass(piston_mass);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_set_piston_rng_seed(
    apo_cuda_langevin_piston_integrator *integrator, const uint64_t seed) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_set_piston_rng_seed";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        integrator->object->setPistonRngSeed(seed);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_set_piston_friction(
    apo_cuda_langevin_piston_integrator *integrator, const double friction) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_set_piston_friction";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        integrator->object->setPistonFriction(friction);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_using_nose_hoover_thermostat(
    bool *flag, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_using_nose_hoover_thermostat";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<bool>(flag, function_name, "flag"));

        *flag = integrator->object->usingNoseHooverThermostat();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_get_thermostat_mass(
    double *mass, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_thermostat_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<double>(mass, function_name, "mass"));

        *mass = integrator->object->getThermostatMass()[0];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_get_thermostat_position(
    double *position, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_thermostat_position";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            position, function_name, "position"));

        *position = integrator->object->getThermostatPosition()[0];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_get_reference_pressure_tensor(
    double *pressure_tensor, const size_t pressure_tensor_len,
    const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_reference_pressure_tensor";
  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        constexpr size_t req_len = 9;

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_output_buffer<double>(
            pressure_tensor, pressure_tensor_len, req_len, function_name,
            "Reference pressure tensor buffer"));

        const CudaContainer<double> &reference_pressure_tensor =
            integrator->object->getReferencePressureTensor();

        for (size_t i = 0; i < req_len; i++)
          pressure_tensor[i] = reference_pressure_tensor[i];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_using_constant_surface_tension(
    bool *flag, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_using_constant_surface_tension";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<bool>(flag, function_name, "flag"));

        *flag = integrator->object->usingConstantSurfaceTension();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_get_surface_tension(
    double *surface_tension,
    const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_surface_tension";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            surface_tension, function_name, "surface_tension"));

        *surface_tension = integrator->object->getSurfaceTension();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_get_num_surfaces(
    int *num_surfaces, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_num_surfaces";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<int>(
            num_surfaces, function_name, "num_surfaces"));

        *num_surfaces = integrator->object->getNumSurfaces();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_get_crystal_type(
    apo_crystal_type *crystal_type,
    const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_crystal_type";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<apo_crystal_type>(
                crystal_type, function_name, "crystal_type"));

        return apocharmm_c::from_crystal_type(
            crystal_type, integrator->object->getCrystalType(), function_name);
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_get_piston_mass(
    size_t *num_mass, double *mass, const size_t mass_len,
    const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_piston_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<size_t>(
            num_mass, function_name, "num_mass"));

        *num_mass = 0;

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        const CudaContainer<double> &piston_mass =
            integrator->object->getPistonMass();

        const size_t req_len = piston_mass.size();

        *num_mass = req_len;

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_output_buffer<double>(
            mass, mass_len, req_len, function_name,
            "Langevin piston mass buffer"));

        for (size_t i = 0; i < req_len; i++)
          mass[i] = piston_mass[i];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_get_piston_friction(
    double *friction, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_piston_friction";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            friction, function_name, "friction"));

        *friction = integrator->object->getPistonFriction();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_get_piston_rng_seed(
    uint64_t *seed, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_piston_rng_seed";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<uint64_t>(
            seed, function_name, "seed"));

        *seed = integrator->object->getPistonRngSeed();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_get_crystal_total_energy(
    double *energy, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_crystal_total_energy";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            energy, function_name, "energy"));

        *energy = integrator->object->getCrystalTotalEnergy();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_get_crystal_potential_energy(
    double *energy, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_crystal_potential_energy";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            energy, function_name, "energy"));

        *energy = integrator->object->getCrystalPotentialEnergy();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_get_crystal_temperature(
    double *temperature,
    const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_get_crystal_temperature";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            temperature, function_name, "temperature"));

        *temperature = integrator->object->getCrystalTemperature();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_langevin_piston_integrator_estimate_thermostat_mass(
    double *mass, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_estimate_thermostat_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<double>(mass, function_name, "mass"));

        *mass = integrator->object->estimateThermostatMass();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_estimate_piston_mass(
    double *mass, const apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_estimate_piston_mass";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<double>(mass, function_name, "mass"));

        *mass = integrator->object->estimatePistonMass();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_langevin_piston_integrator_as_cuda_integrator(
    apo_cuda_integrator **out,
    apo_cuda_langevin_piston_integrator *integrator) {
  const char *function_name =
      "apo_cuda_langevin_piston_integrator_as_cuda_integrator";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::prepare_output_pointer<apo_cuda_integrator>(
                out, function_name, "out"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_handle_object<
                                    apo_cuda_langevin_piston_integrator>(
            integrator, function_name, "CudaLangevinPistonIntegrator"));

        *out = &integrator->base;

        return APO_STATUS_OK;
      },
      function_name);
}
