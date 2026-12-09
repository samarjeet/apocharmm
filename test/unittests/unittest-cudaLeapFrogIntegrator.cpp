// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "ApoCharmmError.h"
#include "AtomSelection.h"
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "Constants.h"
#include "Crystal.h"
#include "CudaLeapFrogIntegrator.h"
#include "ForceManager.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int RANDOM_SEED = 314159;
constexpr int NUM_STEPS = 5;
constexpr int ENERGY_CHECK_STEPS = 20;
constexpr double TIME_STEP = 0.001;
constexpr double TEMPERATURE = 300.0;
constexpr double ENERGY_CHANGE_TOLERANCE = 20.0;
constexpr double DETERMINISTIC_TOLERANCE = 0.0;
constexpr double ROUNDING_TOLERANCE = 1.0e-10;
constexpr double NET_VELOCITY_TOLERANCE = 1.0e-9;

const std::vector<double> BOX_DIMENSIONS = {50.0, 50.0, 50.0};

std::shared_ptr<CharmmContext> CreateContext(const std::string &psfName,
                                             const std::string &crdName,
                                             const bool useConstraints) {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf = std::make_shared<CharmmPSF>(apo_test::GetDataDir() / psfName);
  auto crd = std::make_shared<CharmmCrd>(apo_test::GetDataDir() / crdName);

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setCrystalType(CRYSTAL::CUBIC);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCoordinates(crd);
  ctx->useHolonomicConstraints(useConstraints);
  ctx->setRandomSeed(RANDOM_SEED);
  ctx->assignVelocitiesAtTemperature(TEMPERATURE);

  return ctx;
}

std::shared_ptr<CudaLeapFrogIntegrator>
CreateIntegrator(std::shared_ptr<CharmmContext> ctx) {
  auto integrator = std::make_shared<CudaLeapFrogIntegrator>(TIME_STEP);
  integrator->setRemoveCenterOfMassFrequency(1000);
  integrator->setCharmmContext(ctx);
  return integrator;
}

} // namespace

TEST_CASE("CudaLeapFrogIntegratorConstructorDefaults") {
  CudaLeapFrogIntegrator integrator(TIME_STEP);

  CHECK(std::string(integrator.getIntegratorName()) ==
        "CudaLeapFrogIntegrator");
  CHECK(integrator.getTimeStep() == Approx(TIME_STEP));
  CHECK(integrator.getReferenceTemperature() == Approx(298.15));
  CHECK(integrator.usingLegacyTemperature() == false);
  CHECK(integrator.getRemoveCenterOfMassFrequency() == 0);
  CHECK(integrator.getKineticEnergyEstimators().size() == 4);
  CHECK(integrator.getAverageTemperatureEstimators().size() == 2);
}

TEST_CASE("CudaLeapFrogIntegratorRequiresCenterOfMassInterval") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
  auto integrator = std::make_shared<CudaLeapFrogIntegrator>(TIME_STEP);
  integrator->setCharmmContext(ctx);

  apo_test::CheckApoCharmmError(
      [&]() { integrator->propagate(1); }, ApoCharmmErrorCode::NotInitialized,
      "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
      "removal frequency; set one with setRemoveCenterOfMassFrequency()");
  CHECK(integrator->getTotNumSteps() == 0ULL);
}

TEST_CASE("CudaLeapFrogIntegratorConstrainedStartUpSetsTheVelocities") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto integrator = CreateIntegrator(ctx);

  // With constraints, the start-up recomputes the velocities from its two
  // constrained displacements around the starting coordinates.
  const std::vector<double4> later =
      apo_test::CopyToHost<double4>(integrator->getCoordsDelta());
  const std::vector<double4> earlier =
      apo_test::CopyToHost<double4>(integrator->getCoordsDeltaOld());
  const std::vector<double4> velocities =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
  const double velocityFactor = 0.5 * charmm::constants::timfac / TIME_STEP;

  REQUIRE(velocities.size() == later.size());
  for (std::size_t i = 0; i < velocities.size(); i++) {
    CHECK(velocities[i].x ==
          Approx(velocityFactor * (later[i].x + earlier[i].x)));
    CHECK(velocities[i].y ==
          Approx(velocityFactor * (later[i].y + earlier[i].y)));
    CHECK(velocities[i].z ==
          Approx(velocityFactor * (later[i].z + earlier[i].z)));
  }
}

TEST_CASE("CudaLeapFrogIntegratorShortPropagation") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
  auto integrator = CreateIntegrator(ctx);

  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  integrator->propagate(NUM_STEPS);

  const std::vector<double4> finalCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CHECK(integrator->getTotNumSteps() ==
        static_cast<unsigned long long int>(NUM_STEPS));
  CHECK(integrator->getNumSteps() == NUM_STEPS);
  CHECK(integrator->getAverageTemperatureWindowSize() == NUM_STEPS);
  CHECK(integrator->getPropagationWallTime() > 0.0);

  // The integrator removes the three net translations.
  CHECK(integrator->getNumDegreesOfFreedom() ==
        ctx->getNumDegreesOfFreedom() - 3);

  // The three-point estimator is the mean of the on-step and the two
  // half-step kinetic energies.
  const std::vector<double> kineticEnergies =
      apo_test::CopyToHost<double>(integrator->getKineticEnergyEstimators());
  REQUIRE(kineticEnergies.size() == 4);
  apo_test::CheckFiniteNonnegativeVector(kineticEnergies);
  CHECK(kineticEnergies[0] ==
        Approx((kineticEnergies[1] + kineticEnergies[2] + kineticEnergies[3]) /
               3.0));

  apo_test::CheckFiniteTemperature(integrator->getInstantaneousTemperature());
  apo_test::CheckFiniteTemperature(integrator->getAverageTemperature());
  apo_test::CheckFiniteNonnegativeScalar(
      integrator->getHighFrequencyCorrectedKineticEnergy());

  CHECK((finalCoordinates[0].x != initialCoordinates[0].x ||
         finalCoordinates[0].y != initialCoordinates[0].y ||
         finalCoordinates[0].z != initialCoordinates[0].z));
}

TEST_CASE("CudaLeapFrogIntegratorPassesTheEnergyChangeCheck") {
  // With a tolerance, every step computes the energies and compares the
  // corrected total energy with the previous step's.
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto integrator = CreateIntegrator(ctx);
  integrator->setEnergyChangeTolerance(ENERGY_CHANGE_TOLERANCE);

  CHECK_NOTHROW(integrator->propagate(ENERGY_CHECK_STEPS));
  CHECK(integrator->getHighFrequencyCorrectedTotalEnergy() != 0.0);
}

TEST_CASE("CudaLeapFrogIntegratorKeepsFixedAtomsInPlace") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);

  AtomSelection sodium(ctx->getNumAtoms());
  sodium.set(0);
  ctx->setFixedAtoms(sodium);

  auto integrator = CreateIntegrator(ctx);

  // With a fixed atom, no global motion is removed.
  CHECK(integrator->getNumDegreesOfFreedom() == ctx->getNumDegreesOfFreedom());

  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  integrator->propagate(NUM_STEPS);

  const std::vector<double4> finalCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
  const std::vector<double4> velocities =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());

  CHECK(finalCoordinates[0].x == initialCoordinates[0].x);
  CHECK(finalCoordinates[0].y == initialCoordinates[0].y);
  CHECK(finalCoordinates[0].z == initialCoordinates[0].z);
  CHECK(velocities[0].x == 0.0);
  CHECK(velocities[0].y == 0.0);
  CHECK(velocities[0].z == 0.0);
  CHECK((finalCoordinates[1].x != initialCoordinates[1].x ||
         finalCoordinates[1].y != initialCoordinates[1].y ||
         finalCoordinates[1].z != initialCoordinates[1].z));
}

TEST_CASE("CudaLeapFrogIntegratorDeterministicTrajectory") {
  auto ctx1 = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
  auto ctx2 = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
  auto integrator1 = CreateIntegrator(ctx1);
  auto integrator2 = CreateIntegrator(ctx2);

  integrator1->propagate(NUM_STEPS);
  integrator2->propagate(NUM_STEPS);

  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(ctx1->getCoordinatesChargesDP()),
      apo_test::CopyToHost<double4>(ctx2->getCoordinatesChargesDP()),
      DETERMINISTIC_TOLERANCE);
  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(integrator1->getCoordsDeltaOld()),
      apo_test::CopyToHost<double4>(integrator2->getCoordsDeltaOld()),
      DETERMINISTIC_TOLERANCE);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(integrator1->getKineticEnergyEstimators()),
      apo_test::CopyToHost<double>(integrator2->getKineticEnergyEstimators()),
      DETERMINISTIC_TOLERANCE);
}

TEST_CASE("CudaLeapFrogIntegratorStartsFromVelocitiesAssignedAfterAttaching") {
  auto ctx1 = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto ctx2 = CreateContext("waterbox.psf", "waterbox.crd", true);

  // The second context is attached at rest and gets the first context's
  // velocities afterwards.
  ctx2->setVelocities(std::vector<double>(
      static_cast<std::size_t>(3 * ctx2->getNumAtoms()), 0.0));
  auto integrator1 = CreateIntegrator(ctx1);
  auto integrator2 = CreateIntegrator(ctx2);
  ctx2->setRandomSeed(RANDOM_SEED);
  ctx2->assignVelocitiesAtTemperature(TEMPERATURE);

  integrator1->propagate(NUM_STEPS);
  integrator2->propagate(NUM_STEPS);

  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(ctx1->getCoordinatesChargesDP()),
      apo_test::CopyToHost<double4>(ctx2->getCoordinatesChargesDP()),
      ROUNDING_TOLERANCE);
}

TEST_CASE("CudaLeapFrogIntegratorStartsFromCoordinatesSetAfterARun") {
  auto ctx1 = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto ctx2 = CreateContext("waterbox.psf", "waterbox.crd", true);
  const std::vector<double4> coordinates =
      apo_test::CopyToHost<double4>(ctx2->getCoordinatesChargesDP());
  const std::vector<double4> velocities =
      apo_test::CopyToHost<double4>(ctx2->getVelocitiesInverseMasses());

  // Both runs start without net motion and remove it again in their last step.
  auto integrator1 = CreateIntegrator(ctx1);
  auto integrator2 = CreateIntegrator(ctx2);
  integrator1->setRemoveCenterOfMassFrequency(NUM_STEPS);
  integrator2->setRemoveCenterOfMassFrequency(NUM_STEPS);

  // The second context runs first and then gets its starting state back.
  integrator2->propagate(NUM_STEPS);
  ctx2->setCoordinatesCharges(coordinates);
  ctx2->setVelocitiesInverseMasses(velocities);

  integrator1->propagate(NUM_STEPS);
  integrator2->propagate(NUM_STEPS);

  // A start-up's constraints can move a water's center across the box boundary.
  // The fresh run images its coordinates after its start-up and the restarted
  // run before it, so both are imaged before the comparison.
  ctx1->imageCentering();
  ctx2->imageCentering();

  apo_test::CheckVectorsClose<double4>(
      apo_test::CopyToHost<double4>(ctx1->getCoordinatesChargesDP()),
      apo_test::CopyToHost<double4>(ctx2->getCoordinatesChargesDP()),
      ROUNDING_TOLERANCE);
}

TEST_CASE("CudaLeapFrogIntegratorRemovesNetMotionFromNewVelocities") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto integrator = CreateIntegrator(ctx);
  integrator->propagate(NUM_STEPS);
  const std::vector<double> thermalKineticEnergies =
      apo_test::CopyToHost<double>(integrator->getKineticEnergyEstimators());

  // Velocities that are a pure translation lose all of it, so the next run
  // starts from rest, although no center-of-mass step is due.
  std::vector<double> translation(
      static_cast<std::size_t>(3 * ctx->getNumAtoms()), 0.0);
  for (std::size_t i = 0; i < translation.size(); i += 3)
    translation[i] = 0.01;
  ctx->setVelocities(translation);
  integrator->propagate(1);

  // The run's first step moves the atoms from rest, so the on-step kinetic
  // energy holds only what one step of the forces gives.
  const std::vector<double> kineticEnergies =
      apo_test::CopyToHost<double>(integrator->getKineticEnergyEstimators());
  CHECK(kineticEnergies[1] < 0.1 * thermalKineticEnergies[1]);

  const std::vector<double4> velocities =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
  double momentum[3] = {0.0, 0.0, 0.0};
  double totalMass = 0.0;
  for (const double4 &velocity : velocities) {
    const double mass = 1.0 / velocity.w;
    momentum[0] += mass * velocity.x;
    momentum[1] += mass * velocity.y;
    momentum[2] += mass * velocity.z;
    totalMass += mass;
  }

  // The particle-mesh Ewald forces do not sum exactly to zero, so that step
  // leaves a net momentum, which stays far below the translation's.
  const double limit = 1.0e-3 * translation[0] * totalMass;
  for (const double component : momentum)
    CHECK(component * component < limit * limit);
}

TEST_CASE("CudaLeapFrogIntegratorStartUpRemovesNetMotion") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);

  // Velocities that are a pure translation lose all of it in the start-up
  // that attaching the context runs.
  std::vector<double> translation(
      static_cast<std::size_t>(3 * ctx->getNumAtoms()), 0.0);
  for (std::size_t i = 0; i < translation.size(); i += 3)
    translation[i] = 0.01;
  ctx->setVelocities(translation);
  auto integrator = CreateIntegrator(ctx);

  const std::vector<double4> velocities =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
  double momentum[3] = {0.0, 0.0, 0.0};
  double totalMass = 0.0;
  for (const double4 &velocity : velocities) {
    const double mass = 1.0 / velocity.w;
    momentum[0] += mass * velocity.x;
    momentum[1] += mass * velocity.y;
    momentum[2] += mass * velocity.z;
    totalMass += mass;
  }

  const double limit = NET_VELOCITY_TOLERANCE * totalMass;
  for (const double component : momentum)
    CHECK(component * component < limit * limit);
  CHECK(integrator->getTotNumSteps() == 0ULL);
}
