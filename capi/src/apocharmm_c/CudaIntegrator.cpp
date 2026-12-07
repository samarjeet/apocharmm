// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/CudaIntegrator.h"
#include "apocharmm_c/detail/CharmmContextHandle.h"
#include "apocharmm_c/detail/CudaIntegratorHandle.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/SubscriberHandle.h"
#include "apocharmm_c/detail/Validation.h"

#include <filesystem>

extern "C" apo_status
apo_cuda_integrator_set_time_step(apo_cuda_integrator *integrator,
                                  const double time_step) {
  const char *function_name = "apo_cuda_integrator_set_time_step";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->setTimeStep(time_step);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_set_charmm_context(apo_cuda_integrator *integrator,
                                       apo_charmm_context *context) {
  const char *function_name = "apo_cuda_integrator_set_charmm_context";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_charmm_context>(
                context, function_name, "CharmmContext"));

        integrator->object->setCharmmContext(context->object);
        integrator->context = context->object;

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_set_nonbonded_list_update_frequency(
    apo_cuda_integrator *integrator, const int frequency) {
  const char *function_name =
      "apo_cuda_integrator_set_nonbonded_list_update_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->setNonbondedListUpdateFrequency(frequency);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_set_image_update_frequency(apo_cuda_integrator *integrator,
                                               const int frequency) {
  const char *function_name = "apo_cuda_integrator_set_image_update_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->setImageUpdateFrequency(frequency);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_set_remove_center_of_mass_frequency(
    apo_cuda_integrator *integrator, const int frequency) {
  const char *function_name =
      "apo_cuda_integrator_set_remove_center_of_mass_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->setRemoveCenterOfMassFrequency(frequency);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_set_pressure_frequency(apo_cuda_integrator *integrator,
                                           const int frequency) {
  const char *function_name = "apo_cuda_integrator_set_pressure_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->setPressureFrequency(frequency);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_set_energy_change_tolerance(apo_cuda_integrator *integrator,
                                                const double tolerance) {
  const char *function_name = "apo_cuda_integrator_set_energy_change_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->setEnergyChangeTolerance(tolerance);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_set_reference_temperature(apo_cuda_integrator *integrator,
                                              const double temperature) {
  const char *function_name = "apo_cuda_integrator_set_reference_temperature";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->setReferenceTemperature(temperature);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_use_legacy_temperature(apo_cuda_integrator *integrator,
                                           const bool flag) {
  const char *function_name = "apo_cuda_integrator_use_legacy_temperature";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->useLegacyTemperature(flag);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_reset_averages(apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_reset_averages";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->resetAverages();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_get_integrator_name(const char **integrator_name,
                                        const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_integrator_name";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<const char *>(
            integrator_name, function_name, "integrator_name"));

        // The name is a string literal of the library, so no copy is made.
        *integrator_name = integrator->object->getIntegratorName();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_nonbonded_list_update_frequency(
    int *frequency, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_nonbonded_list_update_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<int>(
            frequency, function_name, "frequency"));

        *frequency = integrator->object->getNonbondedListUpdateFrequency();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_image_update_frequency(
    int *frequency, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_image_update_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<int>(
            frequency, function_name, "frequency"));

        *frequency = integrator->object->getImageUpdateFrequency();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_remove_center_of_mass_frequency(
    int *frequency, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_remove_center_of_mass_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<int>(
            frequency, function_name, "frequency"));

        *frequency = integrator->object->getRemoveCenterOfMassFrequency();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_pressure_frequency(
    int *frequency, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_pressure_frequency";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<int>(
            frequency, function_name, "frequency"));

        *frequency = integrator->object->getPressureFrequency();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_energy_change_tolerance(
    double *tolerance, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_energy_change_tolerance";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            tolerance, function_name, "tolerance"));

        *tolerance = integrator->object->getEnergyChangeTolerance();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_reference_temperature(
    double *temperature, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_reference_temperature";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            temperature, function_name, "temperature"));

        *temperature = integrator->object->getReferenceTemperature();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_using_legacy_temperature(
    bool *flag, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_using_legacy_temperature";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_pointer<bool>(flag, function_name, "flag"));

        *flag = integrator->object->usingLegacyTemperature();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_propagation_wall_time(
    double *wall_time, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_propagation_wall_time";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            wall_time, function_name, "wall_time"));

        *wall_time = integrator->object->getPropagationWallTime();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_total_propagation_wall_time(
    double *wall_time, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_total_propagation_wall_time";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            wall_time, function_name, "wall_time"));

        *wall_time = integrator->object->getTotalPropagationWallTime();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_num_degrees_of_freedom(
    int *num_degrees_of_freedom, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_num_degrees_of_freedom";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<int>(
            num_degrees_of_freedom, function_name, "num_degrees_of_freedom"));

        *num_degrees_of_freedom = integrator->object->getNumDegreesOfFreedom();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_average_temperature(
    double *temperature, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_average_temperature";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            temperature, function_name, "temperature"));

        *temperature = integrator->object->getAverageTemperature();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_instantaneous_temperature(
    double *temperature, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_instantaneous_temperature";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            temperature, function_name, "temperature"));

        *temperature = integrator->object->getInstantaneousTemperature();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy(
    double *energy, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            energy, function_name, "energy"));

        *energy = integrator->object->getHighFrequencyCorrectedKineticEnergy();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_high_frequency_correction(
    double *energy, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_high_frequency_correction";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            energy, function_name, "energy"));

        *energy = integrator->object->getHighFrequencyCorrection();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_get_high_frequency_corrected_total_energy(
    double *energy, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_high_frequency_corrected_total_energy";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            energy, function_name, "energy"));

        *energy = integrator->object->getHighFrequencyCorrectedTotalEnergy();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_instantaneous_pressure_tensor(
    double *pressure_tensor, const size_t pressure_tensor_len,
    const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_instantaneous_pressure_tensor";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        constexpr size_t req_len = 9;

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_output_buffer<double>(
            pressure_tensor, pressure_tensor_len, req_len, function_name,
            "Instantaneous pressure tensor buffer"));

        const CudaContainer<double> &instantaneous_pressure_tensor =
            integrator->object->getInstantaneousPressureTensor();

        for (size_t i = 0; i < req_len; i++)
          pressure_tensor[i] = instantaneous_pressure_tensor[i];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_instantaneous_pressure_scalar(
    double *pressure_scalar, const apo_cuda_integrator *integrator) {
  const char *function_name =
      "apo_cuda_integrator_get_instantaneous_pressure_scalar";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            pressure_scalar, function_name, "pressure_scalar"));

        *pressure_scalar =
            integrator->object->getInstantaneousPressureScalar()[0];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_average_pressure_tensor(
    double *pressure_tensor, const size_t pressure_tensor_len,
    const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_average_pressure_tensor";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        constexpr size_t req_len = 9;

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_output_buffer<double>(
            pressure_tensor, pressure_tensor_len, req_len, function_name,
            "Average pressure tensor buffer"));

        const CudaContainer<double> &average_pressure_tensor =
            integrator->object->getAveragePressureTensor();

        for (size_t i = 0; i < req_len; i++)
          pressure_tensor[i] = average_pressure_tensor[i];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_get_average_pressure_scalar(
    double *pressure_scalar, const apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_get_average_pressure_scalar";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            pressure_scalar, function_name, "pressure_scalar"));

        *pressure_scalar = integrator->object->getAveragePressureScalar()[0];

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_initialize(apo_cuda_integrator *integrator) {
  const char *function_name = "apo_cuda_integrator_initialize";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->initialize();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_subscribe(apo_cuda_integrator *integrator,
                              apo_subscriber *subscriber) {
  const char *function_name = "apo_cuda_integrator_subscribe";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_subscriber>(
                subscriber, function_name, "Subscriber"));

        integrator->object->subscribe(subscriber->object);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_unsubscribe(apo_cuda_integrator *integrator,
                                apo_subscriber *subscriber) {
  const char *function_name = "apo_cuda_integrator_unsubscribe";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_subscriber>(
                subscriber, function_name, "Subscriber"));

        integrator->object->unsubscribe(subscriber->object);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_cuda_integrator_propagate(apo_cuda_integrator *integrator,
                              const int num_steps) {
  const char *function_name = "apo_cuda_integrator_propagate";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        integrator->object->propagate(num_steps);

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_cuda_integrator_initialize_from_restart_file(
    apo_cuda_integrator *integrator, const char *path) {
  const char *function_name =
      "apo_cuda_integrator_initialize_from_restart_file";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_cuda_integrator>(
                integrator, function_name, "CudaIntegrator"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer(
            path, function_name, "Restart file path"));

        integrator->object->initializeFromRestartFile(
            std::filesystem::path(path));

        return APO_STATUS_OK;
      },
      function_name);
}
