// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "CudaIntegrator.h"
#include "apo_test_helpers.h"
#include "apocharmm_c/CharmmContext.h"
#include "apocharmm_c/CudaIntegrator.h"
#include "apocharmm_c/Error.h"
#include "apocharmm_c/Status.h"
#include "apocharmm_c/detail/CharmmContextHandle.h"
#include "apocharmm_c/detail/CudaIntegratorHandle.h"
#include "catch.hpp"

#include <filesystem>
#include <limits>
#include <memory>
#include <string>

namespace {

constexpr int RANDOM_SEED = 314159;
constexpr double TEMPERATURE = 300.0;
constexpr double TIME_STEP = 0.002;

class CudaIntegratorProbe final : public CudaIntegrator {
public:
  using CudaIntegrator::CudaIntegrator;

protected:
  void initializeImpl(void) override { return; }

  void propagateOneStepImpl(void) override { return; }
};

std::shared_ptr<CharmmContext> MakeInitializedContext(void) {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto context = std::make_shared<CharmmContext>(psf, prm);
  context->setBoxDimensions({50.0, 50.0, 50.0});
  context->setCoordinates(crd);
  context->useHolonomicConstraints(false);
  context->setRandomSeed(RANDOM_SEED);
  context->assignVelocitiesAtTemperature(TEMPERATURE);

  return context;
}

apo_cuda_integrator MakeIntegratorHandle(void) {
  apo_cuda_integrator integrator;
  integrator.object = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
  return integrator;
}

apo_charmm_context MakeContextHandle(void) {
  apo_charmm_context context;
  context.object = MakeInitializedContext();
  return context;
}

} // namespace

TEST_CASE("CapiCudaIntegratorSetTimeStep") {
  apo_cuda_integrator integrator = MakeIntegratorHandle();
  apo_cuda_integrator emptyIntegrator;

  CHECK(apo_cuda_integrator_set_time_step(&integrator, 0.001) == APO_STATUS_OK);
  CHECK(integrator.object->getTimeStep() == Approx(0.001));
  CHECK(std::string(apo_last_error()).empty() == true);

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_time_step(nullptr, TIME_STEP),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_time_step: CudaIntegrator is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_time_step(&emptyIntegrator, TIME_STEP),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_time_step: CudaIntegrator object is NULL");

  apo_status status = APO_STATUS_OK;

  CHECK_NOTHROW(status = apo_cuda_integrator_set_time_step(&integrator, 0.0));
  apo_test::CheckNativeError(status, APO_STATUS_INVALID_ARGUMENT,
                             "InvalidArgument",
                             "apo_cuda_integrator_set_time_step",
                             "Time step must be positive; observed 0.000000",
                             "src/CudaIntegrator.cu", "setTimeStep");

  const double infinity = std::numeric_limits<double>::infinity();
  CHECK_NOTHROW(status =
                    apo_cuda_integrator_set_time_step(&integrator, infinity));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_time_step",
      "Time step must be finite; observed " + std::to_string(infinity),
      "src/CudaIntegrator.cu", "setTimeStep");
}

TEST_CASE("CapiCudaIntegratorContextAttachment") {
  apo_cuda_integrator integrator = MakeIntegratorHandle();
  apo_cuda_integrator emptyIntegrator;
  apo_charmm_context context = MakeContextHandle();
  apo_charmm_context emptyContext;

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_charmm_context(nullptr, &context),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_charmm_context: CudaIntegrator is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_charmm_context(&emptyIntegrator, &context),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_charmm_context: CudaIntegrator object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_charmm_context(&integrator, nullptr),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_charmm_context: CharmmContext is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_charmm_context(&integrator, &emptyContext),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_charmm_context: CharmmContext object is NULL");

  apo_charmm_context incompleteContext;
  incompleteContext.object = std::make_shared<CharmmContext>();
  apo_status status = APO_STATUS_OK;

  CHECK_NOTHROW((status = apo_cuda_integrator_set_charmm_context(
                     &integrator, &incompleteContext)));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_set_charmm_context",
      "CharmmContext atom count is not initialized; observed -1",
      "src/CudaIntegrator.cu", "setCharmmContext");
  CHECK(integrator.context == nullptr);
  CHECK(integrator.object->getCharmmContext() == nullptr);

  CHECK(apo_cuda_integrator_set_charmm_context(&integrator, &context) ==
        APO_STATUS_OK);
  CHECK(integrator.context == context.object);
  CHECK(integrator.object->getCharmmContext() == context.object);

  CHECK_NOTHROW(
      (status = apo_cuda_integrator_set_charmm_context(&integrator, &context)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_charmm_context",
      "A CharmmContext object was already set for this CudaIntegrator.",
      "src/CudaIntegrator.cu", "setCharmmContext");
  CHECK(integrator.context == context.object);
  CHECK(integrator.object->getCharmmContext() == context.object);
}

TEST_CASE("CapiCudaIntegratorFrequenciesAndTemperatures") {
  apo_cuda_integrator integrator = MakeIntegratorHandle();
  apo_cuda_integrator emptyIntegrator;
  apo_status status = APO_STATUS_OK;
  int frequency = -1;
  double temperature = -1.0;

  double tolerance = -1.0;
  double energy = -1.0;
  int numDegreesOfFreedom = -1;

  CHECK(apo_cuda_integrator_get_nonbonded_list_update_frequency(
            &frequency, &integrator) == APO_STATUS_OK);
  CHECK(frequency == -1);
  CHECK(apo_cuda_integrator_get_image_update_frequency(
            &frequency, &integrator) == APO_STATUS_OK);
  CHECK(frequency == 50);
  CHECK(apo_cuda_integrator_get_remove_center_of_mass_frequency(
            &frequency, &integrator) == APO_STATUS_OK);
  CHECK(frequency == 0);
  CHECK(apo_cuda_integrator_get_pressure_frequency(&frequency, &integrator) ==
        APO_STATUS_OK);
  CHECK(frequency == 0);
  CHECK(apo_cuda_integrator_get_energy_change_tolerance(
            &tolerance, &integrator) == APO_STATUS_OK);
  CHECK(tolerance == 0.0);
  CHECK(apo_cuda_integrator_get_reference_temperature(
            &temperature, &integrator) == APO_STATUS_OK);
  CHECK(temperature == Approx(298.15));

  // An unattached integrator has no degrees of freedom and no
  // high-frequency terms.
  CHECK(apo_cuda_integrator_get_num_degrees_of_freedom(
            &numDegreesOfFreedom, &integrator) == APO_STATUS_OK);
  CHECK(numDegreesOfFreedom == 0);
  CHECK(apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy(
            &energy, &integrator) == APO_STATUS_OK);
  CHECK(energy == 0.0);
  energy = -1.0;
  CHECK(apo_cuda_integrator_get_high_frequency_correction(
            &energy, &integrator) == APO_STATUS_OK);
  CHECK(energy == 0.0);
  energy = -1.0;
  CHECK(apo_cuda_integrator_get_high_frequency_corrected_total_energy(
            &energy, &integrator) == APO_STATUS_OK);
  CHECK(energy == 0.0);

  // The probe keeps the base class's name and has completed no call.
  const char *integratorName = nullptr;
  double wallTime = -1.0;
  REQUIRE(apo_cuda_integrator_get_integrator_name(
              &integratorName, &integrator) == APO_STATUS_OK);
  REQUIRE(integratorName != nullptr);
  CHECK(std::string(integratorName) == "CudaIntegrator");
  CHECK(apo_cuda_integrator_get_propagation_wall_time(&wallTime, &integrator) ==
        APO_STATUS_OK);
  CHECK(wallTime == 0.0);
  wallTime = -1.0;
  CHECK(apo_cuda_integrator_get_total_propagation_wall_time(
            &wallTime, &integrator) == APO_STATUS_OK);
  CHECK(wallTime == 0.0);

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_integrator_name(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_integrator_name: integrator_name is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_integrator_name(&integratorName,
                                              &emptyIntegrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_integrator_name: CudaIntegrator object is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_propagation_wall_time(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_propagation_wall_time: wall_time is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_total_propagation_wall_time(&wallTime, nullptr),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_total_propagation_wall_time: CudaIntegrator "
      "is NULL");

  CHECK(apo_cuda_integrator_set_nonbonded_list_update_frequency(
            &integrator, 5) == APO_STATUS_OK);
  CHECK(apo_cuda_integrator_set_image_update_frequency(&integrator, 25) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_integrator_set_remove_center_of_mass_frequency(
            &integrator, 100) == APO_STATUS_OK);
  CHECK(apo_cuda_integrator_set_energy_change_tolerance(&integrator, 2.5) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_integrator_set_pressure_frequency(&integrator, 4) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_integrator_set_reference_temperature(&integrator, 315.0) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_integrator_use_legacy_temperature(&integrator, true) ==
        APO_STATUS_OK);

  CHECK(integrator.object->getNonbondedListUpdateFrequency() == 5);
  CHECK(integrator.object->getImageUpdateFrequency() == 25);
  CHECK(integrator.object->getRemoveCenterOfMassFrequency() == 100);
  CHECK(integrator.object->getEnergyChangeTolerance() == 2.5);
  CHECK(integrator.object->getPressureFrequency() == 4);
  CHECK(integrator.object->getReferenceTemperature() == Approx(315.0));
  CHECK(integrator.object->usingLegacyTemperature() == true);
  CHECK(apo_cuda_integrator_get_pressure_frequency(&frequency, &integrator) ==
        APO_STATUS_OK);
  CHECK(frequency == 4);

  bool flag = false;
  CHECK(apo_cuda_integrator_using_legacy_temperature(&flag, &integrator) ==
        APO_STATUS_OK);
  CHECK(flag == true);

  CHECK_NOTHROW(
      (status = apo_cuda_integrator_set_nonbonded_list_update_frequency(
           &integrator, 0)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_nonbonded_list_update_frequency",
      "Nonbonded-list update frequency must be nonzero; observed 0",
      "src/CudaIntegrator.cu", "setNonbondedListUpdateFrequency");

  CHECK_NOTHROW((
      status = apo_cuda_integrator_set_image_update_frequency(&integrator, 0)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_image_update_frequency",
      "Image update frequency must be nonzero; observed 0",
      "src/CudaIntegrator.cu", "setImageUpdateFrequency");

  CHECK_NOTHROW(
      (status = apo_cuda_integrator_set_remove_center_of_mass_frequency(
           &integrator, -1)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_remove_center_of_mass_frequency",
      "Center-of-mass removal frequency must be non-negative; observed -1",
      "src/CudaIntegrator.cu", "setRemoveCenterOfMassFrequency");

  const double infinity = std::numeric_limits<double>::infinity();
  CHECK_NOTHROW((status = apo_cuda_integrator_set_energy_change_tolerance(
                     &integrator, infinity)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_energy_change_tolerance",
      "Energy-change tolerance must be finite; observed " +
          std::to_string(infinity),
      "src/CudaIntegrator.cu", "setEnergyChangeTolerance");

  CHECK_NOTHROW((status = apo_cuda_integrator_set_energy_change_tolerance(
                     &integrator, -1.0)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_energy_change_tolerance",
      "Energy-change tolerance must be non-negative; observed -1.000000",
      "src/CudaIntegrator.cu", "setEnergyChangeTolerance");

  CHECK_NOTHROW(
      (status = apo_cuda_integrator_set_pressure_frequency(&integrator, -1)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_pressure_frequency",
      "Pressure frequency must be non-negative; observed -1",
      "src/CudaIntegrator.cu", "setPressureFrequency");

  CHECK_NOTHROW((status = apo_cuda_integrator_set_reference_temperature(
                     &integrator, -1.0)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_set_reference_temperature",
      "Reference temperature must be non-negative; observed -1.000000",
      "src/CudaIntegrator.cu", "setReferenceTemperature");

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_pressure_frequency(nullptr, 1),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_pressure_frequency: CudaIntegrator is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_reset_averages(&emptyIntegrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_reset_averages: CudaIntegrator object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_pressure_frequency(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_pressure_frequency: frequency is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_using_legacy_temperature(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_using_legacy_temperature: flag is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_image_update_frequency(nullptr, 1),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_image_update_frequency: CudaIntegrator is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_set_energy_change_tolerance(&emptyIntegrator, 1.0),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_set_energy_change_tolerance: CudaIntegrator "
      "object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_image_update_frequency(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_image_update_frequency: frequency is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_energy_change_tolerance(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_energy_change_tolerance: tolerance is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_num_degrees_of_freedom(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_num_degrees_of_freedom: "
      "num_degrees_of_freedom is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy(
          nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy: "
      "energy is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_high_frequency_correction(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_high_frequency_correction: energy is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_high_frequency_corrected_total_energy(
          &energy, &emptyIntegrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_high_frequency_corrected_total_energy: "
      "CudaIntegrator object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_reference_temperature(&temperature,
                                                    &emptyIntegrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_reference_temperature: CudaIntegrator object "
      "is NULL");

  CHECK(apo_cuda_integrator_get_average_temperature(
            &temperature, &integrator) == APO_STATUS_OK);
  CHECK(temperature == 0.0);
  CHECK(apo_cuda_integrator_reset_averages(&integrator) == APO_STATUS_OK);

  CHECK_NOTHROW((status = apo_cuda_integrator_get_instantaneous_temperature(
                     &temperature, &integrator)));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_get_instantaneous_temperature",
      "CharmmContext must be set before computing instantaneous temperature",
      "src/CudaIntegrator.cu", "getInstantaneousTemperature");
}

TEST_CASE("CapiCudaIntegratorPressureGetters") {
  apo_cuda_integrator integrator = MakeIntegratorHandle();
  apo_status status = APO_STATUS_OK;
  double pressureTensor[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double pressureScalar = 0.0;

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_instantaneous_pressure_tensor(pressureTensor, 8,
                                                            &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_instantaneous_pressure_tensor: Instantaneous "
      "pressure tensor buffer is too small");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_average_pressure_tensor(nullptr, 9, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_average_pressure_tensor: Average pressure "
      "tensor buffer is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_get_average_pressure_scalar(nullptr, &integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_get_average_pressure_scalar: pressure_scalar is "
      "NULL");

  const std::string noPressure =
      "No pressure has been computed since the integrator was last "
      "initialized; set a pressure frequency or attach a subscriber that "
      "needs pressure";
  const std::string noAverage =
      "No pressure has been averaged since the averages were last reset";

  CHECK_NOTHROW((status = apo_cuda_integrator_get_instantaneous_pressure_tensor(
                     pressureTensor, 9, &integrator)));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_get_instantaneous_pressure_tensor", noPressure,
      "src/CudaIntegrator.cu", "requirePressure");

  CHECK_NOTHROW((status = apo_cuda_integrator_get_instantaneous_pressure_scalar(
                     &pressureScalar, &integrator)));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_get_instantaneous_pressure_scalar", noPressure,
      "src/CudaIntegrator.cu", "requirePressure");

  CHECK_NOTHROW((status = apo_cuda_integrator_get_average_pressure_tensor(
                     pressureTensor, 9, &integrator)));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_get_average_pressure_tensor", noAverage,
      "src/CudaIntegrator.cu", "requireAveragePressure");

  CHECK_NOTHROW((status = apo_cuda_integrator_get_average_pressure_scalar(
                     &pressureScalar, &integrator)));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_get_average_pressure_scalar", noAverage,
      "src/CudaIntegrator.cu", "requireAveragePressure");

  CHECK(pressureScalar == 0.0);
}

TEST_CASE("CapiCudaIntegratorPropagation") {
  apo_cuda_integrator integrator = MakeIntegratorHandle();
  apo_cuda_integrator emptyIntegrator;
  apo_status status = APO_STATUS_OK;

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_propagate(nullptr, 1), APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_propagate: CudaIntegrator is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_propagate(&emptyIntegrator, 1),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_propagate: CudaIntegrator object is NULL");

  CHECK_NOTHROW((status = apo_cuda_integrator_propagate(&integrator, 0)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_propagate",
      "Number of propagation steps must be positive; observed 0",
      "src/CudaIntegrator.cu", "propagate");
  CHECK(integrator.object->getTotNumSteps() == 0ULL);

  CHECK_NOTHROW((status = apo_cuda_integrator_propagate(&integrator, -1)));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_integrator_propagate",
      "Number of propagation steps must be positive; observed -1",
      "src/CudaIntegrator.cu", "propagate");
  CHECK(integrator.object->getTotNumSteps() == 0ULL);

  CHECK_NOTHROW((status = apo_cuda_integrator_propagate(&integrator, 1)));
  apo_test::CheckNativeError(status, APO_STATUS_NOT_INITIALIZED,
                             "NotInitialized", "apo_cuda_integrator_propagate",
                             "CharmmContext must be set before propagation",
                             "src/CudaIntegrator.cu",
                             "requirePropagationReady");

  apo_charmm_context context = MakeContextHandle();
  REQUIRE(apo_cuda_integrator_set_charmm_context(&integrator, &context) ==
          APO_STATUS_OK);

  // The base integrator removes the three net translations.
  int numDegreesOfFreedom = 0;
  REQUIRE(apo_cuda_integrator_get_num_degrees_of_freedom(
              &numDegreesOfFreedom, &integrator) == APO_STATUS_OK);
  CHECK(numDegreesOfFreedom == context.object->getNumDegreesOfFreedom() - 3);

  // Dynamics with particle-mesh Ewald needs center-of-mass removal.
  CHECK_NOTHROW((status = apo_cuda_integrator_propagate(&integrator, 1)));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_propagate",
      "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
      "removal frequency; set one with setRemoveCenterOfMassFrequency()",
      "src/CudaIntegrator.cu", "propagate");
  CHECK(integrator.object->getTotNumSteps() == 0ULL);

  REQUIRE(apo_cuda_integrator_set_remove_center_of_mass_frequency(
              &integrator, 1000) == APO_STATUS_OK);
  CHECK(apo_cuda_integrator_propagate(&integrator, 1) == APO_STATUS_OK);
  CHECK(integrator.object->getNumSteps() == 1);
  CHECK(integrator.object->getTotNumSteps() == 1ULL);
  CHECK(integrator.object->getCurrentPropagatedStep() == 1);
  CHECK(std::string(apo_last_error()).empty() == true);

  // Only the completed call counts.
  double wallTime = 0.0;
  double totalWallTime = 0.0;
  REQUIRE(apo_cuda_integrator_get_propagation_wall_time(
              &wallTime, &integrator) == APO_STATUS_OK);
  REQUIRE(apo_cuda_integrator_get_total_propagation_wall_time(
              &totalWallTime, &integrator) == APO_STATUS_OK);
  CHECK(wallTime > 0.0);
  CHECK(totalWallTime == wallTime);
}

TEST_CASE("CapiCudaIntegratorRestartInitialization") {
  apo_cuda_integrator integrator = MakeIntegratorHandle();
  apo_cuda_integrator emptyIntegrator;
  apo_status status = APO_STATUS_OK;

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_initialize_from_restart_file(nullptr, "restart.rst"),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_initialize_from_restart_file: CudaIntegrator is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_initialize_from_restart_file(&emptyIntegrator,
                                                       "restart.rst"),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_initialize_from_restart_file: CudaIntegrator "
      "object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_integrator_initialize_from_restart_file(&integrator, nullptr),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_integrator_initialize_from_restart_file: Restart file path is "
      "NULL");

  CHECK_NOTHROW((status = apo_cuda_integrator_initialize_from_restart_file(
                     &integrator, "restart.rst")));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_integrator_initialize_from_restart_file",
      "CharmmContext must be set before initializing from a restart file",
      "src/CudaIntegrator.cu", "initializeFromRestartFile");

  apo_charmm_context context = MakeContextHandle();
  REQUIRE(apo_cuda_integrator_set_charmm_context(&integrator, &context) ==
          APO_STATUS_OK);

  CHECK_NOTHROW((status = apo_cuda_integrator_initialize_from_restart_file(
                     &integrator, "restart.rst")));
  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_IMPLEMENTED, "NotImplemented",
      "apo_cuda_integrator_initialize_from_restart_file",
      "CudaIntegrator::initializeFromRestartFile is not implemented by the "
      "base class",
      "src/CudaIntegrator.cu", "initializeFromRestartFileImpl");
}
