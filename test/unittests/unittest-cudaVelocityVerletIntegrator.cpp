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
#include "CudaVelocityVerletIntegrator.h"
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
constexpr double VELOCITY_CONSTRAINT_TOLERANCE = 1.0e-9;
constexpr double ROUNDING_TOLERANCE = 1.0e-10;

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

std::shared_ptr<CudaVelocityVerletIntegrator>
CreateIntegrator(std::shared_ptr<CharmmContext> ctx) {
  auto integrator = std::make_shared<CudaVelocityVerletIntegrator>(TIME_STEP);
  integrator->setRemoveCenterOfMassFrequency(1000);
  integrator->setCharmmContext(ctx);
  return integrator;
}

} // namespace

TEST_CASE("CudaVelocityVerletIntegratorConstructorDefaults") {
  CudaVelocityVerletIntegrator integrator(TIME_STEP);

  CHECK(std::string(integrator.getIntegratorName()) ==
        "CudaVelocityVerletIntegrator");
  CHECK(integrator.getTimeStep() == Approx(TIME_STEP));
  CHECK(integrator.getReferenceTemperature() == Approx(298.15));
  CHECK(integrator.usingLegacyTemperature() == false);
  CHECK(integrator.getRemoveCenterOfMassFrequency() == 0);
  CHECK(integrator.getKineticEnergyEstimators().size() == 4);
  CHECK(integrator.getAverageTemperatureEstimators().size() == 2);
}

TEST_CASE("CudaVelocityVerletIntegratorRequiresCenterOfMassInterval") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
  auto integrator = std::make_shared<CudaVelocityVerletIntegrator>(TIME_STEP);
  integrator->setCharmmContext(ctx);

  apo_test::CheckApoCharmmError(
      [&]() { integrator->propagate(1); }, ApoCharmmErrorCode::NotInitialized,
      "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
      "removal frequency; set one with setRemoveCenterOfMassFrequency()");
  CHECK(integrator->getTotNumSteps() == 0ULL);
}

TEST_CASE("CudaVelocityVerletIntegratorStartsLikeCharmm") {
  SECTION("WithoutConstraints") {
    auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
    const std::vector<double4> coordinates =
        apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
    const std::vector<double4> velocities =
        apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());

    auto integrator = CreateIntegrator(ctx);

    // The start-up kicks the velocities by half a step with the forces of the
    // starting coordinates, which stay in place.
    const std::size_t numAtoms = static_cast<std::size_t>(ctx->getNumAtoms());
    std::vector<double> gradientX(numAtoms);
    std::vector<double> gradientY(numAtoms);
    std::vector<double> gradientZ(numAtoms);
    ctx->getForces()->getXYZ(gradientX.data(), gradientY.data(),
                             gradientZ.data());
    const std::vector<double4> kicked =
        apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
    const double timeStep = TIME_STEP / charmm::constants::timfac;

    for (std::size_t i = 0; i < numAtoms; i++) {
      const double fact = 0.5 * timeStep * velocities[i].w;
      CHECK(kicked[i].x == Approx(velocities[i].x - fact * gradientX[i]));
      CHECK(kicked[i].y == Approx(velocities[i].y - fact * gradientY[i]));
      CHECK(kicked[i].z == Approx(velocities[i].z - fact * gradientZ[i]));
    }

    apo_test::CheckVectorsClose<double4>(
        apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP()),
        coordinates, 0.0);
    CHECK(integrator->getTotNumSteps() == 0ULL);
  }

  SECTION("WithConstraints") {
    auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);
    const std::vector<double4> coordinates =
        apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

    auto integrator = CreateIntegrator(ctx);

    // The start-up takes one constrained step, which the step counter does not
    // count.
    const std::vector<double4> moved =
        apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
    const std::vector<double4> delta =
        apo_test::CopyToHost<double4>(integrator->getCoordsDelta());
    CHECK(integrator->getTotNumSteps() == 0ULL);
    CHECK((moved[0].x != coordinates[0].x || moved[0].y != coordinates[0].y ||
           moved[0].z != coordinates[0].z));
    CHECK((delta[0].x != 0.0 || delta[0].y != 0.0 || delta[0].z != 0.0));
  }
}

TEST_CASE("CudaVelocityVerletIntegratorShortPropagation") {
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

TEST_CASE("CudaVelocityVerletIntegratorPassesTheEnergyChangeCheck") {
  // With a tolerance, every step computes the energies and compares the
  // corrected total energy with the previous step's.
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto integrator = CreateIntegrator(ctx);
  integrator->setEnergyChangeTolerance(ENERGY_CHANGE_TOLERANCE);

  CHECK_NOTHROW(integrator->propagate(ENERGY_CHECK_STEPS));
  CHECK(integrator->getHighFrequencyCorrectedTotalEnergy() != 0.0);
}

TEST_CASE("CudaVelocityVerletIntegratorPressureIncludesTheConstraintVirial") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto integrator = CreateIntegrator(ctx);
  integrator->setPressureFrequency(1);

  integrator->propagate(2);

  // The internal virial adds the virial of the step's constraint forces to the
  // force virial.
  const std::vector<double> internalVirial =
      apo_test::CopyToHost<double>(integrator->getInternalVirial());
  const std::vector<double> forceVirial =
      apo_test::CopyToHost<double>(ctx->getVirial());
  REQUIRE(internalVirial.size() == 9);
  REQUIRE(forceVirial.size() == 9);
  CHECK(internalVirial[0] != Approx(forceVirial[0]));
  apo_test::CheckFiniteScalar(apo_test::CopyScalarToHost<double>(
      integrator->getInstantaneousPressureScalar()));
  CHECK(integrator->getAveragePressureWindowSize() == 2);
}

TEST_CASE("CudaVelocityVerletIntegratorKeepsFixedAtomsInPlace") {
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

TEST_CASE("CudaVelocityVerletIntegratorDeterministicTrajectory") {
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
      apo_test::CopyToHost<double4>(ctx1->getVelocitiesInverseMasses()),
      apo_test::CopyToHost<double4>(ctx2->getVelocitiesInverseMasses()),
      DETERMINISTIC_TOLERANCE);
  apo_test::CheckVectorsClose<double>(
      apo_test::CopyToHost<double>(integrator1->getKineticEnergyEstimators()),
      apo_test::CopyToHost<double>(integrator2->getKineticEnergyEstimators()),
      DETERMINISTIC_TOLERANCE);
}

TEST_CASE("CudaVelocityVerletIntegratorVelocitiesSatisfyTheConstraints") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd", true);
  auto integrator = CreateIntegrator(ctx);

  integrator->propagate(NUM_STEPS);

  // The relative velocity of each constrained pair of a water is perpendicular
  // to its bond, so no bond length changes.
  const std::vector<double4> coordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
  const std::vector<double4> velocities =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
  const std::vector<int4> waters =
      apo_test::CopyToHost<int4>(ctx->getWaterMolecules());
  REQUIRE(!waters.empty());

  for (const int4 &water : waters) {
    const int atoms[3] = {water.x, water.y, water.z};
    for (int a = 0; a < 3; a++) {
      for (int b = a + 1; b < 3; b++) {
        const double4 &ri = coordinates[atoms[a]];
        const double4 &rj = coordinates[atoms[b]];
        const double4 &vi = velocities[atoms[a]];
        const double4 &vj = velocities[atoms[b]];
        const double rate = (ri.x - rj.x) * (vi.x - vj.x) +
                            (ri.y - rj.y) * (vi.y - vj.y) +
                            (ri.z - rj.z) * (vi.z - vj.z);
        CHECK(rate == Approx(0.0).margin(VELOCITY_CONSTRAINT_TOLERANCE));
      }
    }
  }
}

TEST_CASE("CudaVelocityVerletIntegratorProjectsTheLaterHalfStepVelocities") {
  // The later half-step velocities are the on-step velocities kicked by half a
  // step. With holonomic constraints the kick loses its components along the
  // constraints, which lowers their kinetic energy; without constraints the
  // kick is complete.
  for (const bool useConstraints : {false, true}) {
    INFO("holonomic constraints: " << useConstraints);
    auto ctx = useConstraints
                   ? CreateContext("waterbox.psf", "waterbox.crd", true)
                   : CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
    auto integrator = CreateIntegrator(ctx);
    integrator->propagate(NUM_STEPS);

    const std::size_t numAtoms = static_cast<std::size_t>(ctx->getNumAtoms());
    std::vector<double> gradientX(numAtoms);
    std::vector<double> gradientY(numAtoms);
    std::vector<double> gradientZ(numAtoms);
    ctx->getForces()->getXYZ(gradientX.data(), gradientY.data(),
                             gradientZ.data());
    const std::vector<double4> velocities =
        apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
    const double timeStep = TIME_STEP / charmm::constants::timfac;

    double kickedKineticEnergy = 0.0;
    for (std::size_t i = 0; i < numAtoms; i++) {
      const double fact = 0.5 * timeStep * velocities[i].w;
      const double ux = velocities[i].x - fact * gradientX[i];
      const double uy = velocities[i].y - fact * gradientY[i];
      const double uz = velocities[i].z - fact * gradientZ[i];
      kickedKineticEnergy +=
          0.5 * (ux * ux + uy * uy + uz * uz) / velocities[i].w;
    }

    const std::vector<double> kineticEnergies =
        apo_test::CopyToHost<double>(integrator->getKineticEnergyEstimators());
    REQUIRE(kineticEnergies.size() == 4);
    if (useConstraints)
      CHECK(kineticEnergies[3] < kickedKineticEnergy);
    else
      CHECK(kineticEnergies[3] == Approx(kickedKineticEnergy));
  }
}

TEST_CASE(
    "CudaVelocityVerletIntegratorStartsFromVelocitiesAssignedAfterAttaching") {
  auto ctx1 = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);
  auto ctx2 = CreateContext("nacl_pair.psf", "nacl_pair.cor", false);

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
