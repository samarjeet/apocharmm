// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "AtomSelection.h"
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "Crystal.h"
#include "CudaLangevinPistonIntegrator.h"
#include "CurandStateString.h"
#include "ForceManager.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int RANDOM_SEED = 314159;
constexpr int NUM_STEPS = 3;
constexpr double TIME_STEP = 0.001;
constexpr double TEMPERATURE = 300.0;
constexpr double REFERENCE_TEMPERATURE = 315.0;
constexpr double NOSE_HOOVER_PISTON_MASS = 500.0;
constexpr double LANGEVIN_PISTON_MASS = 5.0;
constexpr double LANGEVIN_PISTON_FRICTION = 5.0;
constexpr std::uint64_t LANGEVIN_PISTON_SEED = 987654321ULL;
constexpr int MAX_PREDICTOR_CORRECTOR_ITERATIONS = 4;
constexpr double DETERMINISTIC_TOLERANCE = 0.0;

const std::vector<double> BOX_DIMENSIONS = {50.0, 50.0, 50.0};
const std::vector<double> REFERENCE_PRESSURE_TENSOR = {1.0, 0.0, 0.0, 0.0, 1.0,
                                                       0.0, 0.0, 0.0, 1.0};

class PistonLifecycleProbe : public CudaLangevinPistonIntegrator {
public:
  using CudaLangevinPistonIntegrator::CudaLangevinPistonIntegrator;
  using CudaLangevinPistonIntegrator::m_LangevinPistonBarostat;
  using CudaLangevinPistonIntegrator::m_ReferenceTemperature;
};

std::shared_ptr<CharmmContext> CreatePistonContext(const CRYSTAL crystalType) {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCrystalType(crystalType);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->setRandomSeed(RANDOM_SEED);
  ctx->assignVelocitiesAtTemperature(TEMPERATURE);

  return ctx;
}

void ConfigureIntegrator(
    std::shared_ptr<CudaLangevinPistonIntegrator> integrator) {
  integrator->useNoseHooverThermostat(true);
  integrator->setReferenceTemperature(REFERENCE_TEMPERATURE);
  integrator->setThermostatMass(NOSE_HOOVER_PISTON_MASS);
  integrator->setMaxPredictorCorrectorIterations(
      MAX_PREDICTOR_CORRECTOR_ITERATIONS);
  integrator->useLegacyTemperature(false);

  integrator->setReferencePressureTensor(REFERENCE_PRESSURE_TENSOR);
  integrator->useConstantSurfaceTension(false);
  integrator->setPistonMass({LANGEVIN_PISTON_MASS});
  integrator->setPistonRngSeed(LANGEVIN_PISTON_SEED);
  integrator->setRngSequencePos(0ULL);
  integrator->setPistonFriction(LANGEVIN_PISTON_FRICTION);
  integrator->setRemoveCenterOfMassFrequency(1000);

  return;
}

void CheckIntegratorStateMatches(
    std::shared_ptr<CudaLangevinPistonIntegrator> left,
    std::shared_ptr<CudaLangevinPistonIntegrator> right,
    const double tolerance) {
  CHECK(left->getReferenceTemperature() ==
        Approx(right->getReferenceTemperature()).margin(tolerance));
  CHECK(left->usingLegacyTemperature() == right->usingLegacyTemperature());
  CHECK(left->getMaxPredictorCorrectorIterations() ==
        right->getMaxPredictorCorrectorIterations());
  CHECK(left->getCrystalType() == right->getCrystalType());
  CHECK(left->getPistonRngSeed() == right->getPistonRngSeed());
  CHECK(left->getRngSequencePos() == right->getRngSequencePos());

  CHECK(apo_test::CopyScalarToHost<double>(left->getThermostatMass()) ==
        Approx(apo_test::CopyScalarToHost<double>(right->getThermostatMass()))
            .margin(tolerance));
  CHECK(
      apo_test::CopyScalarToHost<double>(left->getThermostatPosition()) ==
      Approx(apo_test::CopyScalarToHost<double>(right->getThermostatPosition()))
          .margin(tolerance));
  CHECK(left->getCrystalPotentialEnergy() ==
        Approx(right->getCrystalPotentialEnergy()).margin(tolerance));
  CHECK(left->getCrystalTemperature() ==
        Approx(right->getCrystalTemperature()).margin(tolerance));
  CHECK(
      apo_test::CopyScalarToHost<double>(left->getThermostatVelocity()) ==
      Approx(apo_test::CopyScalarToHost<double>(right->getThermostatVelocity()))
          .margin(tolerance));
  CHECK(apo_test::CopyScalarToHost<double>(left->getThermostatVelocityOld()) ==
        Approx(apo_test::CopyScalarToHost<double>(
                   right->getThermostatVelocityOld()))
            .margin(tolerance));
  CHECK(apo_test::CopyScalarToHost<double>(left->getThermostatForce()) ==
        Approx(apo_test::CopyScalarToHost<double>(right->getThermostatForce()))
            .margin(tolerance));
  CHECK(
      apo_test::CopyScalarToHost<double>(left->getThermostatForceOld()) ==
      Approx(apo_test::CopyScalarToHost<double>(right->getThermostatForceOld()))
          .margin(tolerance));

  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getReferencePressureTensor()),
      apo_test::CopyToHost<double>(right->getReferencePressureTensor()),
      tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonMass()),
      apo_test::CopyToHost<double>(right->getPistonMass()), tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonPosition()),
      apo_test::CopyToHost<double>(right->getPistonPosition()), tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonPositionHalfStep()),
      apo_test::CopyToHost<double>(right->getPistonPositionHalfStep()),
      tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonVelocity()),
      apo_test::CopyToHost<double>(right->getPistonVelocity()), tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonDelta()),
      apo_test::CopyToHost<double>(right->getPistonDelta()), tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonDeltaOld()),
      apo_test::CopyToHost<double>(right->getPistonDeltaOld()), tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonDeltaPredicted()),
      apo_test::CopyToHost<double>(right->getPistonDeltaPredicted()),
      tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getPistonPressureDifference()),
      apo_test::CopyToHost<double>(right->getPistonPressureDifference()),
      tolerance);

  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getKineticEnergyEstimators()),
      apo_test::CopyToHost<double>(right->getKineticEnergyEstimators()),
      tolerance);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(left->getAverageTemperatureEstimators()),
      apo_test::CopyToHost<double>(right->getAverageTemperatureEstimators()),
      tolerance);

  return;
}

} // namespace

TEST_CASE("CudaLangevinPistonIntegratorConstructorDefaults") {
  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);

  CHECK(integrator->getTimeStep() == Approx(TIME_STEP));
  CHECK(integrator->getReferenceTemperature() == Approx(298.15));
  CHECK(integrator->usingLegacyTemperature() == false);
  CHECK(integrator->getMaxPredictorCorrectorIterations() == 3);
  CHECK(integrator->getCrystalType() == CRYSTAL::UNSET);
  CHECK(integrator->getRngSequencePos() == 0ULL);
  CHECK(integrator->usingNoseHooverThermostat() == false);
  CHECK(integrator->usingConstantSurfaceTension() == false);
  CHECK(integrator->getSurfaceTension() == 0.0);
  CHECK(integrator->getNumSurfaces() == 2);
  CHECK(integrator->getPistonFriction() == 0.0);
  CHECK(integrator->getCrystalTotalEnergy() == 0.0);
  CHECK(integrator->getCrystalPotentialEnergy() == 0.0);
  CHECK(integrator->getCrystalTemperature() == 0.0);
  CHECK(std::string(integrator->getIntegratorName()) ==
        "CudaLangevinPistonIntegrator");

  CHECK(apo_test::CopyScalarToHost<double>(integrator->getThermostatMass()) ==
        Approx(100.0));
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator->getThermostatPosition()) == Approx(0.0));
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator->getThermostatVelocity()) == Approx(0.0));
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator->getThermostatVelocityOld()) == Approx(0.0));
  CHECK(apo_test::CopyScalarToHost<double>(integrator->getThermostatForce()) ==
        Approx(0.0));
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator->getThermostatForceOld()) == Approx(0.0));

  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost(integrator->getReferencePressureTensor()),
      REFERENCE_PRESSURE_TENSOR, 0.0);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost(integrator->getKineticEnergyEstimators()),
      std::vector<double>{0.0, 0.0, 0.0, 0.0}, 0.0);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost(integrator->getAverageTemperatureEstimators()),
      std::vector<double>{0.0, 0.0}, 0.0);
  CHECK(integrator->getAveragePressureWindowSize() == 0);

  CHECK(integrator->getPistonMass().size() == 0);
}

TEST_CASE("CudaLangevinPistonIntegratorSettersAndCrystalType") {
  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);

  SECTION("RejectsPressureAndPistonSetterBeforeCrystalType") {
    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonMass({1.0}); },
        ApoCharmmErrorCode::NotInitialized,
        "Attach a CharmmContext with a crystal type before setting the "
        "Langevin piston mass");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonFriction(1.0); },
        ApoCharmmErrorCode::NotInitialized,
        "Attach a CharmmContext with a crystal type before setting the "
        "Langevin piston friction");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setReferencePressureTensor({1.0, 0.0}); },
        ApoCharmmErrorCode::InvalidArgument,
        "Reference pressure tensor must contain exactly 9 elements; observed "
        "2");
  }

  SECTION("CubicCrystal") {
    integrator->setReferenceTemperature(REFERENCE_TEMPERATURE);
    integrator->setThermostatMass(NOSE_HOOVER_PISTON_MASS);
    integrator->setThermostatVelocity(0.125);
    integrator->setThermostatVelocityOld(-0.25);
    integrator->setThermostatForce(0.5);
    integrator->setThermostatForceOld(-0.75);
    integrator->setMaxPredictorCorrectorIterations(
        MAX_PREDICTOR_CORRECTOR_ITERATIONS);
    integrator->useLegacyTemperature(true);
    integrator->setReferencePressureTensor(REFERENCE_PRESSURE_TENSOR);
    integrator->useConstantSurfaceTension(false);
    integrator->setCharmmContext(CreatePistonContext(CRYSTAL::CUBIC));
    integrator->setPistonMass({LANGEVIN_PISTON_MASS});
    integrator->setPistonRngSeed(LANGEVIN_PISTON_SEED);
    integrator->setRngSequencePos(4ULL);
    integrator->setPistonFriction(LANGEVIN_PISTON_FRICTION);
    integrator->useNoseHooverThermostat(true);
    integrator->setThermostatPosition(0.5);
    integrator->useConstantSurfaceTension(true);
    integrator->setSurfaceTension(20.0);
    integrator->setNumSurfaces(1);

    CHECK(integrator->getPistonFriction() == LANGEVIN_PISTON_FRICTION);
    CHECK(integrator->usingNoseHooverThermostat() == true);
    CHECK(apo_test::CopyScalarToHost<double>(
              integrator->getThermostatPosition()) == Approx(0.5));
    CHECK(integrator->usingConstantSurfaceTension() == true);
    CHECK(integrator->getSurfaceTension() == 20.0);
    CHECK(integrator->getNumSurfaces() == 1);
    CHECK(integrator->getReferenceTemperature() ==
          Approx(REFERENCE_TEMPERATURE));
    CHECK(integrator->usingLegacyTemperature() == true);
    CHECK(integrator->getMaxPredictorCorrectorIterations() ==
          MAX_PREDICTOR_CORRECTOR_ITERATIONS);
    CHECK(integrator->getCrystalType() == CRYSTAL::CUBIC);
    CHECK(integrator->getPistonRngSeed() == LANGEVIN_PISTON_SEED);
    CHECK(integrator->getRngSequencePos() == 4ULL);

    CHECK(apo_test::CopyScalarToHost<double>(integrator->getThermostatMass()) ==
          Approx(NOSE_HOOVER_PISTON_MASS));
    apo_test::CheckVectorsClose<double>(
        apo_test::CopyToHost<double>(integrator->getReferencePressureTensor()),
        REFERENCE_PRESSURE_TENSOR, 0.0);
    apo_test::CheckVectorsClose<double>(
        apo_test::CopyToHost<double>(integrator->getPistonMass()),
        std::vector<double>{LANGEVIN_PISTON_MASS}, 0.0);

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonMass({1.0, 2.0}); },
        ApoCharmmErrorCode::InvalidArgument,
        "Langevin piston mass must contain 1 element(s); observed 2");
  }

  SECTION("TetragonalCrystal") {
    integrator->setCharmmContext(CreatePistonContext(CRYSTAL::TETRAGONAL));
    integrator->setPistonMass({1.0, 2.0});

    CHECK(integrator->getCrystalType() == CRYSTAL::TETRAGONAL);
    apo_test::CheckVectorsClose<double>(
        apo_test::CopyToHost<double>(integrator->getPistonMass()),
        std::vector<double>{1.0, 2.0}, 0.0);

    CHECK(integrator->getPistonPosition().size() == 2);
    CHECK(integrator->getPistonPressureDifference().size() == 2);
  }

  SECTION("OrthorhombicCrystal") {
    integrator->setCharmmContext(CreatePistonContext(CRYSTAL::ORTHORHOMBIC));
    integrator->setPistonMass({1.0, 2.0, 3.0});

    CHECK(integrator->getCrystalType() == CRYSTAL::ORTHORHOMBIC);
    apo_test::CheckVectorsClose<double>(
        apo_test::CopyToHost<double>(integrator->getPistonMass()),
        std::vector<double>{1.0, 2.0, 3.0}, 0.0);

    CHECK(integrator->getPistonPosition().size() == 3);
    CHECK(integrator->getPistonPressureDifference().size() == 3);
  }
}

TEST_CASE("CudaLangevinPistonIntegratorRejectsInvalidValues") {
  const double infinity = std::numeric_limits<double>::infinity();
  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);

  SECTION("ScalarSetters") {
    apo_test::CheckApoCharmmError(
        [&]() { integrator->setReferenceTemperature(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Reference temperature must be finite; observed " +
            std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setReferenceTemperature(-1.0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Reference temperature must be non-negative; observed -1.000000");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setThermostatMass(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Thermostat mass must be finite; observed " + std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setThermostatMass(-1.0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Thermostat mass must be non-negative; observed -1.000000");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setThermostatPosition(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Thermostat position must be finite; observed " +
            std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setThermostatVelocity(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Thermostat velocity must be finite; observed " +
            std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setThermostatVelocityOld(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Previous thermostat velocity must be finite; observed " +
            std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setThermostatForce(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Thermostat force must be finite; observed " +
            std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setThermostatForceOld(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Previous thermostat force must be finite; observed " +
            std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setSurfaceTension(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Surface tension must be finite; observed " + std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setNumSurfaces(0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Number of surfaces must be positive; observed 0");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setMaxPredictorCorrectorIterations(0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Maximum predictor-corrector iterations must be positive; observed 0");
  }

  SECTION("PressureTensor") {
    apo_test::CheckApoCharmmError(
        [&]() { integrator->setReferencePressureTensor({1.0, 0.0}); },
        ApoCharmmErrorCode::InvalidArgument,
        "Reference pressure tensor must contain exactly 9 elements; observed "
        "2");

    std::vector<double> pressure(9, 0.0);
    pressure[4] = infinity;

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setReferencePressureTensor(pressure); },
        ApoCharmmErrorCode::InvalidArgument,
        "Reference pressure tensor values must be finite; non-finite value at "
        "index 4");
  }

  SECTION("PistonMassAndFriction") {
    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonMass({1.0}); },
        ApoCharmmErrorCode::NotInitialized,
        "Attach a CharmmContext with a crystal type before setting the "
        "Langevin piston mass");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonFriction(1.0); },
        ApoCharmmErrorCode::NotInitialized,
        "Attach a CharmmContext with a crystal type before setting the "
        "Langevin piston friction");

    integrator->setCharmmContext(CreatePistonContext(CRYSTAL::CUBIC));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonMass({1.0, 2.0}); },
        ApoCharmmErrorCode::InvalidArgument,
        "Langevin piston mass must contain 1 element(s); observed 2");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonMass({infinity}); },
        ApoCharmmErrorCode::InvalidArgument,
        "Langevin piston mass values must be finite; non-finite value at index "
        "0");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonMass({-1.0}); },
        ApoCharmmErrorCode::InvalidArgument,
        "Langevin piston mass values must be non-negative; observed -1.000000 "
        "at index 0");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonFriction(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Langevin piston friction must be finite; observed " +
            std::to_string(infinity));

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setPistonFriction(-1.0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Langevin piston friction must be non-negative; observed -1.000000");
  }

  SECTION("RngStates") {
    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates("INVALID"); },
        ApoCharmmErrorCode::NotInitialized,
        "Attach a CharmmContext with a crystal type before setting RNG states");

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator->getRngStates()); },
        ApoCharmmErrorCode::NotInitialized,
        "Attach a CharmmContext with a crystal type before retrieving RNG "
        "states");

    integrator->setCharmmContext(CreatePistonContext(CRYSTAL::CUBIC));

    CHECK_NOTHROW(integrator->getRngStates());

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates("INVALID"); },
        ApoCharmmErrorCode::InvalidArgument,
        "Curand state string has invalid prefix");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates("APO_PHILOX_V1:0"); },
        ApoCharmmErrorCode::InvalidArgument,
        "Curand state string is missing sequence position");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates("APO_PHILOX_V1:BAD:1:1:"); },
        ApoCharmmErrorCode::InvalidArgument,
        "Curand state string has invalid sequence position");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates("APO_PHILOX_V1:0:BAD:1:"); },
        ApoCharmmErrorCode::InvalidArgument,
        "Curand state string has invalid state count");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates("APO_PHILOX_V1:0:1:BAD:"); },
        ApoCharmmErrorCode::InvalidArgument,
        "Curand state string has invalid state size");

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates("APO_PHILOX_V1:0:0:1:"); },
        ApoCharmmErrorCode::Runtime,
        "Curand state string was written with a different curand state size");

    const std::string emptyHex =
        "APO_PHILOX_V1:0:1:" +
        std::to_string(sizeof(curandStatePhilox4_32_10_t)) + ":";

    apo_test::CheckApoCharmmError([&]() { integrator->setRngStates(emptyHex); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Curand state string has invalid hex length");

    const std::vector<curandStatePhilox4_32_10_t> oneState(1);
    std::string invalidHex = apo::curand_states_to_string(0ULL, oneState);
    REQUIRE(invalidHex.empty() == false);
    invalidHex.back() = 'G';

    unsigned long long int parsedPosition = 42ULL;
    std::vector<curandStatePhilox4_32_10_t> parsedStates(2);

    apo_test::CheckApoCharmmError(
        [&]() {
          apo::curand_states_from_string(parsedPosition, parsedStates,
                                         invalidHex);
        },
        ApoCharmmErrorCode::InvalidArgument,
        "Invalid hex digit in curand state string");

    CHECK(parsedPosition == 42ULL);
    CHECK(parsedStates.size() == 2);

    const std::vector<curandStatePhilox4_32_10_t> twoStates(2);
    const std::string wrongCount =
        apo::curand_states_to_string(0ULL, twoStates);

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates(wrongCount); },
        ApoCharmmErrorCode::InvalidArgument,
        "RNG state count must match Langevin piston degrees of freedom; "
        "expected 1, observed 2");

    const std::size_t stateSize = sizeof(curandStatePhilox4_32_10_t);
    const std::size_t maximumSize = std::numeric_limits<std::size_t>::max();
    const std::size_t overflowingCount = maximumSize / stateSize + 1;

    const std::string byteCountOverflow =
        "APO_PHILOX_V1:0:" + std::to_string(overflowingCount) + ":" +
        std::to_string(stateSize) + ":";

    apo_test::CheckApoCharmmError(
        [&]() { integrator->setRngStates(byteCountOverflow); },
        ApoCharmmErrorCode::InvalidArgument,
        "Curand state string byte count is out of range");
  }

  SECTION("ContextDependentGetters") {
    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator->getInstantaneousTemperature()); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before computing instantaneous temperature");

    apo_test::CheckApoCharmmError(
        [&]() {
          static_cast<void>(integrator->getInstantaneousSurfaceTension());
        },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before computing instantaneous surface "
        "tension");

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator->estimateThermostatMass()); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before estimating the thermostat mass");

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator->estimatePistonMass()); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before estimating the Langevin piston "
        "mass");
  }
}

TEST_CASE("CudaLangevinPistonIntegratorResetAverages") {
  auto ctx = CreatePistonContext(CRYSTAL::CUBIC);
  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  integrator->setCharmmContext(ctx);
  ConfigureIntegrator(integrator);

  integrator->propagate(NUM_STEPS);

  CHECK(integrator->getAverageTemperatureWindowSize() == NUM_STEPS);
  CHECK(integrator->getAveragePressureWindowSize() == NUM_STEPS);

  integrator->resetAverages();

  CHECK(integrator->getAverageTemperatureWindowSize() == 0);
  CHECK(integrator->getAveragePressureWindowSize() == 0);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(
          integrator->getAverageTemperatureEstimators()),
      std::vector<double>{0.0, 0.0}, 0.0);

  apo_test::CheckApoCharmmError(
      [&]() { static_cast<void>(integrator->getAveragePressureTensor()); },
      ApoCharmmErrorCode::NotInitialized,
      "No pressure has been averaged since the averages were last reset");

  apo_test::CheckApoCharmmError(
      [&]() { static_cast<void>(integrator->getAveragePressureScalar()); },
      ApoCharmmErrorCode::NotInitialized,
      "No pressure has been averaged since the averages were last reset");

  // The reset keeps the latest pressure.
  apo_test::CheckFiniteVector(apo_test::CopyToHost<double>(
      integrator->getInstantaneousPressureTensor()));
}

TEST_CASE("CudaLangevinPistonIntegratorRequireCrystalTypeBeforeContext") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->setRandomSeed(RANDOM_SEED);
  ctx->assignVelocitiesAtTemperature(TEMPERATURE);

  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);

  apo_test::CheckApoCharmmError(
      [&]() { integrator->setCharmmContext(ctx); },
      ApoCharmmErrorCode::NotInitialized,
      "Crystal type must be configured before this operation");

  CHECK(integrator->getCharmmContext() == nullptr);
}

TEST_CASE("CudaLangevinPistonIntegratorContextInitialization") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCrystalType(CRYSTAL::CUBIC);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->setRandomSeed(RANDOM_SEED);
  ctx->assignVelocitiesAtTemperature(TEMPERATURE);

  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  integrator->setCharmmContext(ctx);
  ConfigureIntegrator(integrator);

  CHECK(integrator->getCharmmContext() == ctx);
  CHECK(integrator->getCoordsDelta().size() == 2);
  CHECK(integrator->getCoordsDeltaOld().size() == 2);
  CHECK(integrator->getPistonMass().size() == 1);
  CHECK(integrator->getRngSequencePos() == 0ULL);

  apo_test::CheckApoCharmmError(
      [&]() { integrator->setCharmmContext(ctx); },
      ApoCharmmErrorCode::InvalidArgument,
      "A CharmmContext object was already set for this CudaIntegrator.");
}

TEST_CASE("CudaLangevinPistonIntegratorRejectsFixedAtoms") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCrystalType(CRYSTAL::CUBIC);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);

  AtomSelection sodium(ctx->getNumAtoms());
  sodium.set(0);
  ctx->setFixedAtoms(sodium);

  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  apo_test::CheckApoCharmmError(
      [&]() { integrator->setCharmmContext(ctx); },
      ApoCharmmErrorCode::NotImplemented,
      "CudaLangevinPistonIntegrator does not support fixed atoms; fixed atoms "
      "do not work for constant-pressure simulations");
}

TEST_CASE("CudaLangevinPistonIntegratorDefaultMasses") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCrystalType(CRYSTAL::CUBIC);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->setRandomSeed(RANDOM_SEED);
  ctx->assignVelocitiesAtTemperature(TEMPERATURE);

  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  integrator->setPistonRngSeed(LANGEVIN_PISTON_SEED);
  integrator->setRngSequencePos(0ULL);
  integrator->setCharmmContext(ctx);
  integrator->setPistonFriction(0.0);

  constexpr double expectedMass = 0.02 * (22.9898 + 35.45);
  constexpr double expectedNoseHooverMass = 0.2 * (22.9898 + 35.45);

  // Attachment keeps the default masses; the estimates are other choices.
  CHECK(apo_test::CopyScalarToHost<double>(integrator->getPistonMass()) == 0.0);
  CHECK(integrator->estimatePistonMass() ==
        Approx(expectedMass).margin(1.0e-4));
  CHECK(apo_test::CopyScalarToHost<double>(integrator->getThermostatMass()) ==
        Approx(100.0));
  CHECK(integrator->estimateThermostatMass() ==
        Approx(expectedNoseHooverMass).margin(1.0e-4));
}

TEST_CASE("CudaLangevinPistonIntegratorShortPropagation") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCrystalType(CRYSTAL::CUBIC);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->setRandomSeed(RANDOM_SEED);
  ctx->assignVelocitiesAtTemperature(TEMPERATURE);

  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  integrator->setCharmmContext(ctx);
  ConfigureIntegrator(integrator);
  integrator->resetAverages();

  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
  const std::vector<double> initialBoxDimensions = ctx->getBoxDimensions();

  integrator->propagate(NUM_STEPS);

  const std::vector<double4> finalCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
  const std::vector<double> finalBoxDimensions = ctx->getBoxDimensions();

  CHECK(integrator->getCurrentPropagatedStep() == NUM_STEPS);
  CHECK(integrator->getTotNumSteps() ==
        static_cast<unsigned long long int>(NUM_STEPS));
  CHECK(integrator->getNumSteps() == NUM_STEPS);
  CHECK(
      integrator->getRngSequencePos() ==
      static_cast<unsigned long long int>(MAX_PREDICTOR_CORRECTOR_ITERATIONS) *
          NUM_STEPS);

  apo_test::CheckFiniteTemperature(integrator->getInstantaneousTemperature());
  apo_test::CheckFiniteScalar(integrator->getCrystalPotentialEnergy());
  apo_test::CheckFiniteTemperature(integrator->getCrystalTemperature());

  apo_test::CheckFiniteNonnegativeVector(
      apo_test::CopyToHost<double>(integrator->getKineticEnergyEstimators()));
  apo_test::CheckFiniteNonnegativeVector(apo_test::CopyToHost<double>(
      integrator->getAverageTemperatureEstimators()));
  CHECK(integrator->getAveragePressureWindowSize() == NUM_STEPS);
  apo_test::CheckFiniteVector(apo_test::CopyToHost<double>(
      integrator->getInstantaneousPressureTensor()));
  apo_test::CheckFiniteScalar(apo_test::CopyScalarToHost<double>(
      integrator->getInstantaneousPressureScalar()));
  apo_test::CheckFiniteVector(
      apo_test::CopyToHost<double>(integrator->getAveragePressureTensor()));
  apo_test::CheckFiniteScalar(apo_test::CopyScalarToHost<double>(
      integrator->getAveragePressureScalar()));

  REQUIRE(finalCoordinates.size() == initialCoordinates.size());
  CHECK(((finalCoordinates[0].x != initialCoordinates[0].x) ||
         (finalCoordinates[0].y != initialCoordinates[0].y) ||
         (finalCoordinates[0].z != initialCoordinates[0].z)));

  REQUIRE(finalBoxDimensions.size() == initialBoxDimensions.size());
  CHECK(std::isfinite(finalBoxDimensions[0]));
  CHECK(std::isfinite(finalBoxDimensions[1]));
  CHECK(std::isfinite(finalBoxDimensions[2]));
}

TEST_CASE("CudaLangevinPistonIntegratorDeterministicTrajectory") {
  auto prm1 = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                 "toppar_water_ions.str");
  auto prm2 = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                 "toppar_water_ions.str");

  auto psf1 =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto psf2 =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto crd1 =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");
  auto crd2 =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx1 = std::make_shared<CharmmContext>(psf1, prm1);
  ctx1->setBoxDimensions(BOX_DIMENSIONS);
  ctx1->setCrystalType(CRYSTAL::CUBIC);
  ctx1->setCoordinates(crd1);
  ctx1->useHolonomicConstraints(false);
  ctx1->setRandomSeed(RANDOM_SEED);
  ctx1->assignVelocitiesAtTemperature(TEMPERATURE);

  auto ctx2 = std::make_shared<CharmmContext>(psf2, prm2);
  ctx2->setBoxDimensions(BOX_DIMENSIONS);
  ctx2->setCrystalType(CRYSTAL::CUBIC);
  ctx2->setCoordinates(crd2);
  ctx2->useHolonomicConstraints(false);
  ctx2->setRandomSeed(RANDOM_SEED);
  ctx2->assignVelocitiesAtTemperature(TEMPERATURE);

  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(ctx1->getCoordinatesChargesDP()),
      apo_test::CopyToHost<double4>(ctx2->getCoordinatesChargesDP()),
      DETERMINISTIC_TOLERANCE);
  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(ctx1->getVelocitiesInverseMasses()),
      apo_test::CopyToHost<double4>(ctx2->getVelocitiesInverseMasses()),
      DETERMINISTIC_TOLERANCE);

  auto integrator1 = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  integrator1->setCharmmContext(ctx1);
  ConfigureIntegrator(integrator1);

  auto integrator2 = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  integrator2->setCharmmContext(ctx2);
  ConfigureIntegrator(integrator2);

  CheckIntegratorStateMatches(integrator1, integrator2,
                              DETERMINISTIC_TOLERANCE);

  const std::vector<double4> initialCoordinates1 =
      apo_test::CopyToHost<double4>(ctx1->getCoordinatesChargesDP());
  const std::vector<double4> initialCoordinates2 =
      apo_test::CopyToHost<double4>(ctx2->getCoordinatesChargesDP());

  integrator1->propagate(NUM_STEPS);
  integrator2->propagate(NUM_STEPS);

  const std::vector<double4> finalCoordinates1 =
      apo_test::CopyToHost<double4>(ctx1->getCoordinatesChargesDP());
  const std::vector<double4> finalCoordinates2 =
      apo_test::CopyToHost<double4>(ctx2->getCoordinatesChargesDP());

  apo_test::CheckVectorsClose<double4>(finalCoordinates1, finalCoordinates2,
                                       DETERMINISTIC_TOLERANCE);
  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(ctx1->getVelocitiesInverseMasses()),
      apo_test::CopyToHost<double4>(ctx2->getVelocitiesInverseMasses()),
      DETERMINISTIC_TOLERANCE);
  CheckIntegratorStateMatches(integrator1, integrator2,
                              DETERMINISTIC_TOLERANCE);

  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(
          integrator1->getInstantaneousPressureTensor()),
      apo_test::CopyToHost<double>(
          integrator2->getInstantaneousPressureTensor()),
      DETERMINISTIC_TOLERANCE);
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator1->getInstantaneousPressureScalar()) ==
        Approx(apo_test::CopyScalarToHost<double>(
                   integrator2->getInstantaneousPressureScalar()))
            .margin(DETERMINISTIC_TOLERANCE));
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(integrator1->getAveragePressureTensor()),
      apo_test::CopyToHost<double>(integrator2->getAveragePressureTensor()),
      DETERMINISTIC_TOLERANCE);
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator1->getAveragePressureScalar()) ==
        Approx(apo_test::CopyScalarToHost<double>(
                   integrator2->getAveragePressureScalar()))
            .margin(DETERMINISTIC_TOLERANCE));

  CHECK(integrator1->getCurrentPropagatedStep() == NUM_STEPS);
  CHECK(integrator2->getCurrentPropagatedStep() == NUM_STEPS);
  CHECK(
      integrator1->getRngSequencePos() ==
      static_cast<unsigned long long int>(MAX_PREDICTOR_CORRECTOR_ITERATIONS) *
          NUM_STEPS);
  CHECK(
      integrator2->getRngSequencePos() ==
      static_cast<unsigned long long int>(MAX_PREDICTOR_CORRECTOR_ITERATIONS) *
          NUM_STEPS);

  CHECK(((finalCoordinates1[0].x != initialCoordinates1[0].x) ||
         (finalCoordinates1[0].y != initialCoordinates1[0].y) ||
         (finalCoordinates1[0].z != initialCoordinates1[0].z)));
  CHECK(((finalCoordinates2[0].x != initialCoordinates2[0].x) ||
         (finalCoordinates2[0].y != initialCoordinates2[0].y) ||
         (finalCoordinates2[0].z != initialCoordinates2[0].z)));
}

TEST_CASE("CudaLangevinPistonIntegratorUsesContextCrystalAndPreservesMass") {
  auto ctx = CreatePistonContext(CRYSTAL::ORTHORHOMBIC);
  auto integrator = std::make_shared<PistonLifecycleProbe>(TIME_STEP);
  integrator->setCharmmContext(ctx);
  CHECK(integrator->getCrystalType() == ctx->getCrystalType());
  CHECK(integrator->getCrystalType() == CRYSTAL::ORTHORHOMBIC);
  REQUIRE(integrator->getPistonMass().size() == 3);
  integrator->setPistonMass({1.0, 2.0, 3.0});
  integrator->setPistonFriction(LANGEVIN_PISTON_FRICTION);
  integrator->initialize();
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(integrator->getPistonMass()),
      std::vector<double>{1.0, 2.0, 3.0}, 0.0);
  CHECK(integrator->m_LangevinPistonBarostat.getFriction() ==
        LANGEVIN_PISTON_FRICTION);
}

TEST_CASE("CudaLangevinPistonIntegratorReinitializesChangedCrystalPhase") {
  auto ctx = CreatePistonContext(CRYSTAL::CUBIC);
  auto integrator = std::make_shared<PistonLifecycleProbe>(TIME_STEP);
  integrator->setCharmmContext(ctx);
  ConfigureIntegrator(integrator);
  integrator->propagate(2);
  integrator->setThermostatVelocity(2.0);
  integrator->setThermostatVelocityOld(3.0);
  integrator->setThermostatForce(4.0);
  integrator->setThermostatForceOld(5.0);
  const auto velocities =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
  const auto completedSteps = integrator->getTotNumSteps();
  const auto sequence = integrator->getRngSequencePos();
  const auto seed = integrator->getPistonRngSeed();
  const std::string oldRng = integrator->getRngStates();
  const CudaLeapFrogIntegrator &leapfrog = *integrator;
  const CudaLangevinPistonIntegrator &constant = *integrator;

  ctx->setCrystalType(CRYSTAL::ORTHORHOMBIC);
  CHECK(integrator->getCrystalType() == CRYSTAL::ORTHORHOMBIC);
  const auto stale = [&](auto operation) {
    apo_test::CheckApoCharmmError(
        operation, ApoCharmmErrorCode::NotInitialized,
        "Langevin piston state does not match the context crystal type; "
        "reinitialize the integrator");
  };
  stale([&]() { integrator->setPistonMass({1.0, 2.0, 3.0}); });
  stale([&]() { integrator->setPistonFriction(9.0); });
  stale([&]() { integrator->setReferenceTemperature(400.0); });
  stale([&]() { integrator->setThermostatVelocity(8.0); });
  stale([&]() { integrator->setPistonRngSeed(12); });
  stale([&]() { integrator->setRngSequencePos(99); });
  stale([&]() { integrator->setRngStates(oldRng); });
  stale([&]() { static_cast<void>(integrator->getRngStates()); });
  stale([&]() { static_cast<void>(integrator->getPistonMass()); });
  stale([&]() { static_cast<void>(constant.getPistonVelocity()); });
  stale([&]() { static_cast<void>(integrator->getPistonDelta()); });
  stale([&]() { static_cast<void>(leapfrog.getCoordsDeltaOld()); });
  stale([&]() { static_cast<void>(integrator->getCoordsDelta()); });
  stale([&]() { integrator->initializeFromRestartFile("missing.rst"); });
  stale([&]() { integrator->propagate(1); });
  CHECK(integrator->m_LangevinPistonBarostat.getFriction() ==
        LANGEVIN_PISTON_FRICTION);
  CHECK(integrator->m_ReferenceTemperature == REFERENCE_TEMPERATURE);
  CHECK(integrator->m_LangevinPistonBarostat.getRngSeed() == seed);
  CHECK(integrator->m_LangevinPistonBarostat.getRngSequencePos() == sequence);
  CHECK(integrator->getTotNumSteps() == completedSteps);

  integrator->initialize();
  CHECK(integrator->m_LangevinPistonBarostat.getDegreesOfFreedom() == 3);
  REQUIRE(integrator->getPistonMass().size() == 3);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(integrator->getPistonMass()),
      std::vector<double>(3, 0.0), 0.0);
  // The start-up removes the net motion that the two steps left in the
  // velocities.
  std::vector<double4> expectedVelocities = velocities;
  double momentum[3] = {0.0, 0.0, 0.0};
  double totalMass = 0.0;
  for (const double4 &velocity : velocities) {
    const double mass = 1.0 / velocity.w;
    momentum[0] += mass * velocity.x;
    momentum[1] += mass * velocity.y;
    momentum[2] += mass * velocity.z;
    totalMass += mass;
  }
  for (double4 &velocity : expectedVelocities) {
    velocity.x -= momentum[0] / totalMass;
    velocity.y -= momentum[1] / totalMass;
    velocity.z -= momentum[2] / totalMass;
  }
  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses()),
      expectedVelocities, 0.0);
  CHECK(integrator->getTotNumSteps() == completedSteps);
  CHECK(integrator->getRngSequencePos() == sequence);
  CHECK(integrator->getPistonRngSeed() == seed);
  CHECK(integrator->m_LangevinPistonBarostat.getFriction() ==
        LANGEVIN_PISTON_FRICTION);
  CHECK(apo_test::CopyScalarToHost<double>(integrator->getThermostatMass()) ==
        NOSE_HOOVER_PISTON_MASS);
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator->getThermostatVelocity()) == 0.0);
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator->getThermostatVelocityOld()) == 0.0);
  CHECK(apo_test::CopyScalarToHost<double>(integrator->getThermostatForce()) ==
        0.0);
  CHECK(apo_test::CopyScalarToHost<double>(
            integrator->getThermostatForceOld()) == 0.0);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(integrator->getPistonDelta()),
      std::vector<double>(3, 0.0), 0.0);
  CHECK(integrator->getAveragePressureWindowSize() == 0);
  CHECK(integrator->getAverageTemperatureWindowSize() == 0);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(
          integrator->getAverageTemperatureEstimators()),
      std::vector<double>(2, 0.0), 0.0);
  unsigned long long parsedSequence = 0;
  std::vector<curandStatePhilox4_32_10_t> parsedStates;
  apo::curand_states_from_string(parsedSequence, parsedStates,
                                 integrator->getRngStates());
  CHECK(parsedSequence == sequence);
  CHECK(parsedStates.size() == 3);
  integrator->setPistonMass({1.0, 2.0, 3.0});
  CHECK_NOTHROW(integrator->propagate(1));
  CHECK(integrator->getTotNumSteps() == completedSteps + 1);
}

TEST_CASE("CudaLangevinPistonIntegratorRejectsMutatedCrystalBox") {
  auto ctx = CreatePistonContext(CRYSTAL::CUBIC);
  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);
  integrator->setCharmmContext(ctx);
  ctx->getBoxDimensions()[1] = 51.0;
  const std::string message =
      "Box dimensions (50.000000, 51.000000, 50.000000) are incompatible "
      "with the cubic (X == Y == Z) crystal type";
  apo_test::CheckApoCharmmError([&]() { integrator->initialize(); },
                                ApoCharmmErrorCode::InvalidArgument, message);
  apo_test::CheckApoCharmmError([&]() { integrator->propagate(1); },
                                ApoCharmmErrorCode::InvalidArgument, message);
}

TEST_CASE("CudaLangevinPistonIntegratorRestartValidation") {
  const std::filesystem::path missingFilePath = "missing.rst";

  auto integrator = std::make_shared<CudaLangevinPistonIntegrator>(TIME_STEP);

  apo_test::CheckApoCharmmError(
      [&]() { integrator->initializeFromRestartFile(missingFilePath); },
      ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must be set before initializing from a restart file");

  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCrystalType(CRYSTAL::CUBIC);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(false);
  ctx->setRandomSeed(RANDOM_SEED);
  ctx->assignVelocitiesAtTemperature(TEMPERATURE);

  integrator->setCharmmContext(ctx);
  ConfigureIntegrator(integrator);

  apo_test::CheckApoCharmmError(
      [&]() { integrator->initializeFromRestartFile(missingFilePath); },
      ApoCharmmErrorCode::Runtime,
      "Could not open restart file: " + missingFilePath.string());

  const std::filesystem::path truncatedFilePath =
      "cudaLangevinPistonIntegrator-truncated.rst";
  std::string truncatedHeader(28, ' ');
  truncatedHeader.replace(0, 4, "REST");
  truncatedHeader.replace(4, 6, "    52");
  truncatedHeader.replace(10, 6, "     1");
  truncatedHeader.replace(18, 4, "CUBI");

  apo_test::RemoveIfExists(truncatedFilePath);
  apo_test::WriteTextFile(truncatedFilePath,
                          truncatedHeader +
                              "\n\n       0 !NTITLE followed by title\n"
                              "\n !CRYSTAL PARAMETERS\n");

  apo_test::CheckApoCharmmError(
      [&]() { integrator->initializeFromRestartFile(truncatedFilePath); },
      ApoCharmmErrorCode::Runtime,
      "Unexpected end of file while reading XTLABC in restart "
      "file \"" +
          truncatedFilePath.string() + "\"");

  apo_test::RemoveIfExists(truncatedFilePath);

  CHECK(integrator->getCrystalType() == CRYSTAL::CUBIC);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(integrator->getPistonMass()),
      std::vector<double>{LANGEVIN_PISTON_MASS}, 0.0);
}
