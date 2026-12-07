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
#include "Crystal.h"
#include "apo_test_helpers.h"
#include "apocharmm_c/CudaVelocityVerletIntegrator.h"
#include "apocharmm_c/Error.h"
#include "apocharmm_c/Status.h"
#include "apocharmm_c/detail/CudaVelocityVerletIntegratorHandle.h"
#include "catch.hpp"

#include <limits>
#include <memory>
#include <string>

namespace {

constexpr double TIME_STEP = 0.001;

apo_cuda_velocity_verlet_integrator *CreateIntegrator(void) {
  apo_cuda_velocity_verlet_integrator *integrator = nullptr;

  const apo_status status =
      apo_cuda_velocity_verlet_integrator_create(&integrator, TIME_STEP);

  REQUIRE(status == APO_STATUS_OK);
  REQUIRE(integrator != nullptr);

  return integrator;
}

} // namespace

TEST_CASE("CapiCudaVelocityVerletConstructionAndDestruction") {
  SECTION("NullOutputPointer") {
    apo_status status = APO_STATUS_OK;

    CHECK_NOTHROW(status = apo_cuda_velocity_verlet_integrator_create(
                      nullptr, TIME_STEP));

    apo_test::CheckStatusAndDiagnostic(
        status, APO_STATUS_INVALID_ARGUMENT,
        "apo_cuda_velocity_verlet_integrator_create: out pointer is NULL");
  }

  SECTION("ZeroTimeStep") {
    apo_cuda_velocity_verlet_integrator *integrator = nullptr;
    apo_status status = APO_STATUS_OK;

    CHECK_NOTHROW(
        status = apo_cuda_velocity_verlet_integrator_create(&integrator, 0.0));

    CHECK(integrator == nullptr);

    apo_test::CheckNativeError(status, APO_STATUS_INVALID_ARGUMENT,
                               "InvalidArgument",
                               "apo_cuda_velocity_verlet_integrator_create",
                               "Time step must be positive; observed 0.000000",
                               "src/CudaIntegrator.cu", "setTimeStep");
  }

  SECTION("InfiniteTimeStep") {
    const double infinity = std::numeric_limits<double>::infinity();

    apo_cuda_velocity_verlet_integrator *integrator = nullptr;
    apo_status status = APO_STATUS_OK;

    CHECK_NOTHROW(status = apo_cuda_velocity_verlet_integrator_create(
                      &integrator, infinity));

    CHECK(integrator == nullptr);

    apo_test::CheckNativeError(
        status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
        "apo_cuda_velocity_verlet_integrator_create",
        "Time step must be finite; observed " + std::to_string(infinity),
        "src/CudaIntegrator.cu", "setTimeStep");
  }

  SECTION("DestroyIsNoThrow") {
    apo_cuda_velocity_verlet_integrator *integrator = CreateIntegrator();

    CHECK_NOTHROW(apo_cuda_velocity_verlet_integrator_destroy(integrator));
    CHECK_NOTHROW(apo_cuda_velocity_verlet_integrator_destroy(nullptr));
  }
}

TEST_CASE("CapiCudaVelocityVerletBaseViewValidation") {
  apo_cuda_velocity_verlet_integrator *integrator = CreateIntegrator();
  apo_cuda_velocity_verlet_integrator emptyIntegrator;
  apo_cuda_integrator *base = nullptr;

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_velocity_verlet_integrator_as_cuda_integrator(nullptr,
                                                             integrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_velocity_verlet_integrator_as_cuda_integrator: out pointer is "
      "NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_velocity_verlet_integrator_as_cuda_integrator(&base, nullptr),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_velocity_verlet_integrator_as_cuda_integrator: "
      "CudaVelocityVerletIntegrator is NULL");
  CHECK(base == nullptr);
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_velocity_verlet_integrator_as_cuda_integrator(&base,
                                                             &emptyIntegrator),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_velocity_verlet_integrator_as_cuda_integrator: "
      "CudaVelocityVerletIntegrator object is NULL");
  CHECK(base == nullptr);

  CHECK_NOTHROW(apo_cuda_velocity_verlet_integrator_destroy(integrator));
}

TEST_CASE("CapiCudaVelocityVerletPropagatesThroughBaseView") {
  apo_cuda_velocity_verlet_integrator *integrator = CreateIntegrator();
  apo_cuda_integrator *base = nullptr;

  REQUIRE(apo_cuda_velocity_verlet_integrator_as_cuda_integrator(
              &base, integrator) == APO_STATUS_OK);
  REQUIRE(base != nullptr);

  const char *integratorName = nullptr;
  REQUIRE(apo_cuda_integrator_get_integrator_name(&integratorName, base) ==
          APO_STATUS_OK);
  REQUIRE(integratorName != nullptr);
  CHECK(std::string(integratorName) == "CudaVelocityVerletIntegrator");

  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setCrystalType(CRYSTAL::CUBIC);
  ctx->setBoxDimensions({50.0, 50.0, 50.0});
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->assignVelocitiesAtTemperature(300.0);

  // Propagation with particle-mesh Ewald needs center-of-mass removal. With a
  // tolerance, every step compares its total energy with the previous step's.
  REQUIRE(apo_cuda_integrator_set_remove_center_of_mass_frequency(base, 1000) ==
          APO_STATUS_OK);
  REQUIRE(apo_cuda_integrator_set_energy_change_tolerance(base, 20.0) ==
          APO_STATUS_OK);
  integrator->object->setCharmmContext(ctx);

  REQUIRE(apo_cuda_integrator_propagate(base, 5) == APO_STATUS_OK);

  double wallTime = 0.0;
  REQUIRE(apo_cuda_integrator_get_propagation_wall_time(&wallTime, base) ==
          APO_STATUS_OK);
  CHECK(wallTime > 0.0);

  // The integrator removes the three net translations.
  int numDegreesOfFreedom = 0;
  REQUIRE(apo_cuda_integrator_get_num_degrees_of_freedom(
              &numDegreesOfFreedom, base) == APO_STATUS_OK);
  CHECK(numDegreesOfFreedom == ctx->getNumDegreesOfFreedom() - 3);

  double temperature = 0.0;
  REQUIRE(apo_cuda_integrator_get_instantaneous_temperature(
              &temperature, base) == APO_STATUS_OK);
  apo_test::CheckFiniteTemperature(temperature);

  double totalEnergy = 0.0;
  REQUIRE(apo_cuda_integrator_get_high_frequency_corrected_total_energy(
              &totalEnergy, base) == APO_STATUS_OK);
  apo_test::CheckFiniteScalar(totalEnergy);

  CHECK_NOTHROW(apo_cuda_velocity_verlet_integrator_destroy(integrator));
}
