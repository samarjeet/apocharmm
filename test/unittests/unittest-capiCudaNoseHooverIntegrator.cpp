// BEGINLICENSE
//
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
#include "apo_test_helpers.h"
#include "apocharmm_c/CudaNoseHooverIntegrator.h"
#include "apocharmm_c/Error.h"
#include "apocharmm_c/Status.h"
#include "apocharmm_c/detail/CudaNoseHooverIntegratorHandle.h"
#include "catch.hpp"

#include <limits>
#include <memory>
#include <string>

namespace {

constexpr double TIME_STEP = 0.001;

apo_cuda_nose_hoover_integrator *CreateIntegrator(void) {
  apo_cuda_nose_hoover_integrator *integrator = nullptr;

  const apo_status status =
      apo_cuda_nose_hoover_integrator_create(&integrator, TIME_STEP);

  REQUIRE(status == APO_STATUS_OK);
  REQUIRE(integrator != nullptr);

  return integrator;
}

} // namespace

TEST_CASE("CapiCudaNoseHooverConstructionAndDestruction") {
  SECTION("NullOutputPointer") {
    apo_status status = APO_STATUS_OK;

    CHECK_NOTHROW(
        status = apo_cuda_nose_hoover_integrator_create(nullptr, TIME_STEP));

    apo_test::CheckStatusAndDiagnostic(
        status, APO_STATUS_INVALID_ARGUMENT,
        "apo_cuda_nose_hoover_integrator_create: out pointer is NULL");
  }

  SECTION("ZeroTimeStep") {
    apo_cuda_nose_hoover_integrator *integrator = nullptr;
    apo_status status = APO_STATUS_OK;

    CHECK_NOTHROW(status =
                      apo_cuda_nose_hoover_integrator_create(&integrator, 0.0));

    CHECK(integrator == nullptr);

    apo_test::CheckNativeError(status, APO_STATUS_INVALID_ARGUMENT,
                               "InvalidArgument",
                               "apo_cuda_nose_hoover_integrator_create",
                               "Time step must be positive; observed 0.000000",
                               "src/CudaIntegrator.cu", "setTimeStep");
  }

  SECTION("InfiniteTimeStep") {
    const double infinity = std::numeric_limits<double>::infinity();

    apo_cuda_nose_hoover_integrator *integrator = nullptr;
    apo_status status = APO_STATUS_OK;

    CHECK_NOTHROW(
        status = apo_cuda_nose_hoover_integrator_create(&integrator, infinity));

    CHECK(integrator == nullptr);

    apo_test::CheckNativeError(
        status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
        "apo_cuda_nose_hoover_integrator_create",
        "Time step must be finite; observed " + std::to_string(infinity),
        "src/CudaIntegrator.cu", "setTimeStep");
  }

  SECTION("DestroyIsNoThrow") {
    apo_cuda_nose_hoover_integrator *integrator = CreateIntegrator();

    CHECK_NOTHROW(apo_cuda_nose_hoover_integrator_destroy(integrator));
    CHECK_NOTHROW(apo_cuda_nose_hoover_integrator_destroy(nullptr));
  }
}

TEST_CASE("CapiCudaNoseHooverThermostatMass") {
  const double infinity = std::numeric_limits<double>::infinity();

  apo_cuda_nose_hoover_integrator *integrator = CreateIntegrator();
  apo_status status = APO_STATUS_OK;
  double value = -1.0;

  // The defaults: a heat bath of mass 100 at rest, and no extended-system
  // energies before a step.
  CHECK(apo_cuda_nose_hoover_integrator_get_thermostat_mass(
            &value, integrator) == APO_STATUS_OK);
  CHECK(value == 100.0);
  value = -1.0;
  CHECK(apo_cuda_nose_hoover_integrator_get_thermostat_position(
            &value, integrator) == APO_STATUS_OK);
  CHECK(value == 0.0);
  value = -1.0;
  CHECK(apo_cuda_nose_hoover_integrator_get_crystal_total_energy(
            &value, integrator) == APO_STATUS_OK);
  CHECK(value == 0.0);
  value = -1.0;
  CHECK(apo_cuda_nose_hoover_integrator_get_crystal_potential_energy(
            &value, integrator) == APO_STATUS_OK);
  CHECK(value == 0.0);

  // Zero is accepted and turns the coupling off.
  CHECK(apo_cuda_nose_hoover_integrator_set_thermostat_mass(integrator, 0.0) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_nose_hoover_integrator_get_thermostat_mass(
            &value, integrator) == APO_STATUS_OK);
  CHECK(value == 0.0);

  CHECK(apo_cuda_nose_hoover_integrator_set_thermostat_mass(
            integrator, 500.0) == APO_STATUS_OK);

  CHECK_NOTHROW(status = apo_cuda_nose_hoover_integrator_set_thermostat_mass(
                    integrator, -1.0));

  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_nose_hoover_integrator_set_thermostat_mass",
      "Thermostat mass must be non-negative; observed -1.000000",
      "src/CudaNoseHooverThermostat.cu", "setMass");

  CHECK_NOTHROW(status = apo_cuda_nose_hoover_integrator_set_thermostat_mass(
                    integrator, infinity));

  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_nose_hoover_integrator_set_thermostat_mass",
      "Thermostat mass must be finite; observed " + std::to_string(infinity),
      "src/CudaNoseHooverThermostat.cu", "setMass");

  // A rejected mass leaves the previous one in place.
  CHECK(apo_cuda_nose_hoover_integrator_get_thermostat_mass(
            &value, integrator) == APO_STATUS_OK);
  CHECK(value == 500.0);

  CHECK_NOTHROW(apo_cuda_nose_hoover_integrator_destroy(integrator));
}

TEST_CASE("CapiCudaNoseHooverEstimatesTheThermostatMass") {
  apo_cuda_nose_hoover_integrator *integrator = CreateIntegrator();
  apo_status status = APO_STATUS_OK;
  double estimate = 0.0;

  CHECK_NOTHROW(status =
                    apo_cuda_nose_hoover_integrator_estimate_thermostat_mass(
                        &estimate, integrator));

  apo_test::CheckNativeError(
      status, APO_STATUS_NOT_INITIALIZED, "NotInitialized",
      "apo_cuda_nose_hoover_integrator_estimate_thermostat_mass",
      "CharmmContext must be set before estimating the thermostat mass",
      "src/CudaNoseHooverIntegrator.cu", "estimateThermostatMass");

  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions({50.0, 50.0, 50.0});
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->assignVelocitiesAtTemperature(300.0);
  integrator->object->setCharmmContext(ctx);

  // The estimate is 0.2 times the total mass, and the mass keeps its value.
  CHECK(apo_cuda_nose_hoover_integrator_estimate_thermostat_mass(
            &estimate, integrator) == APO_STATUS_OK);
  CHECK(estimate == Approx(0.2 * (22.9898 + 35.45)).margin(1.0e-4));

  double mass = 0.0;
  CHECK(apo_cuda_nose_hoover_integrator_get_thermostat_mass(
            &mass, integrator) == APO_STATUS_OK);
  CHECK(mass == 100.0);

  CHECK_NOTHROW(apo_cuda_nose_hoover_integrator_destroy(integrator));
}

TEST_CASE("CapiCudaNoseHooverValidatesPointersAndHandles") {
  apo_cuda_nose_hoover_integrator *integrator = CreateIntegrator();
  apo_cuda_nose_hoover_integrator emptyIntegrator;
  apo_cuda_integrator *base = nullptr;
  double value = 0.0;

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_set_thermostat_mass(nullptr, 1.0),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_set_thermostat_mass: "
      "CudaNoseHooverIntegrator is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_set_thermostat_mass(&emptyIntegrator,
                                                          1.0),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_set_thermostat_mass: "
      "CudaNoseHooverIntegrator object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_get_thermostat_mass(&value, nullptr),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_get_thermostat_mass: "
      "CudaNoseHooverIntegrator is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_get_thermostat_mass(nullptr, integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_get_thermostat_mass: mass is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_get_thermostat_position(nullptr,
                                                              integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_get_thermostat_position: position is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_get_crystal_total_energy(nullptr,
                                                               integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_get_crystal_total_energy: energy is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_get_crystal_potential_energy(nullptr,
                                                                   integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_get_crystal_potential_energy: energy "
      "is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_estimate_thermostat_mass(nullptr,
                                                               integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_estimate_thermostat_mass: mass is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_as_cuda_integrator(nullptr, integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_as_cuda_integrator: out pointer is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_nose_hoover_integrator_as_cuda_integrator(&base,
                                                         &emptyIntegrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_nose_hoover_integrator_as_cuda_integrator: "
      "CudaNoseHooverIntegrator object is NULL");
  CHECK(base == nullptr);

  CHECK_NOTHROW(apo_cuda_nose_hoover_integrator_destroy(integrator));
}

TEST_CASE("CapiCudaNoseHooverBaseView") {
  apo_cuda_nose_hoover_integrator *integrator = CreateIntegrator();
  apo_cuda_integrator *base = nullptr;

  REQUIRE(apo_cuda_nose_hoover_integrator_as_cuda_integrator(
              &base, integrator) == APO_STATUS_OK);
  REQUIRE(base != nullptr);

  CHECK(apo_cuda_integrator_set_reference_temperature(base, 315.0) ==
        APO_STATUS_OK);
  CHECK(integrator->object->getReferenceTemperature() == Approx(315.0));

  double temperature = 0.0;
  CHECK(apo_cuda_integrator_get_reference_temperature(&temperature, base) ==
        APO_STATUS_OK);
  CHECK(temperature == Approx(315.0));

  const char *integratorName = nullptr;
  REQUIRE(apo_cuda_integrator_get_integrator_name(&integratorName, base) ==
          APO_STATUS_OK);
  REQUIRE(integratorName != nullptr);
  CHECK(std::string(integratorName) == "CudaNoseHooverIntegrator");

  CHECK_NOTHROW(apo_cuda_nose_hoover_integrator_destroy(integrator));
}
