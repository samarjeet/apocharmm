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
#include "CudaABNRMinimizer.h"
#include "CudaMinimizer.h"
#include "CudaSteepestDescentMinimizer.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

const std::vector<double> BOX_DIMENSIONS = {50.0, 50.0, 50.0};

std::shared_ptr<CharmmContext> CreateContext(const std::string &psfName,
                                             const std::string &crdName) {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf = std::make_shared<CharmmPSF>(apo_test::GetDataDir() / psfName);
  auto crd = std::make_shared<CharmmCrd>(apo_test::GetDataDir() / crdName);

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCoordinates(crd);

  return ctx;
}

double ComputeEnergy(std::shared_ptr<CharmmContext> ctx) {
  ctx->calculatePotentialEnergy();
  return apo_test::CopyScalarToHost<double>(ctx->getPotentialEnergy());
}

double Distance(const double4 &a, const double4 &b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  const double dz = a.z - b.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

TEST_CASE("CudaSteepestDescentMinimizerDefaultsAndValidation") {
  const double infinity = std::numeric_limits<double>::infinity();

  CudaSteepestDescentMinimizer minimizer;

  // CHARMM's defaults: STEP 0.02, NPRINT 10, and no tolerance.
  CHECK(minimizer.getCharmmContext() == nullptr);
  CHECK(minimizer.getStepSize() == 0.02);
  CHECK(minimizer.getPrintFrequency() == 10);
  CHECK(minimizer.getEnergyTolerance() == 0.0);
  CHECK(minimizer.getGradientTolerance() == 0.0);
  CHECK(minimizer.getStepTolerance() == 0.0);
  CHECK(minimizer.getOutputFile().empty());
  CHECK(minimizer.getMinimizationWallTime() == 0.0);
  CHECK(minimizer.getTotalMinimizationWallTime() == 0.0);

  apo_test::CheckApoCharmmError(
      [&]() { minimizer.setStepSize(0.0); },
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization step size must be finite and positive; observed 0.000000");
  apo_test::CheckApoCharmmError(
      [&]() { minimizer.setStepSize(infinity); },
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization step size must be finite and positive; observed " +
          std::to_string(infinity));
  apo_test::CheckApoCharmmError(
      [&]() { minimizer.setPrintFrequency(-1); },
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization print frequency must not be negative; observed -1");
  apo_test::CheckApoCharmmError(
      [&]() { minimizer.setEnergyTolerance(-1.0); },
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization energy tolerance must be finite and non-negative; "
      "observed -1.000000");
  apo_test::CheckApoCharmmError(
      [&]() { minimizer.setGradientTolerance(infinity); },
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization gradient tolerance must be finite and non-negative; "
      "observed " +
          std::to_string(infinity));
  apo_test::CheckApoCharmmError(
      [&]() { minimizer.setStepTolerance(-1.0); },
      ApoCharmmErrorCode::InvalidArgument,
      "Minimization step tolerance must be finite and non-negative; observed "
      "-1.000000");

  apo_test::CheckApoCharmmError(
      [&]() { minimizer.minimize(0); }, ApoCharmmErrorCode::InvalidArgument,
      "Number of minimization steps must be positive; observed 0");
  apo_test::CheckApoCharmmError(
      [&]() { minimizer.minimize(1); }, ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must be set before minimization");
  apo_test::CheckApoCharmmError([&]() { minimizer.setCharmmContext(nullptr); },
                                ApoCharmmErrorCode::InvalidArgument,
                                "CharmmContext must not be null");

  minimizer.setStepSize(0.05);
  minimizer.setPrintFrequency(0);
  minimizer.setEnergyTolerance(1.0e-4);
  minimizer.setGradientTolerance(1.0e-3);
  minimizer.setStepTolerance(1.0e-6);

  CHECK(minimizer.getStepSize() == 0.05);
  CHECK(minimizer.getPrintFrequency() == 0);
  CHECK(minimizer.getEnergyTolerance() == 1.0e-4);
  CHECK(minimizer.getGradientTolerance() == 1.0e-3);
  CHECK(minimizer.getStepTolerance() == 1.0e-6);

  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");
  minimizer.setCharmmContext(ctx);
  CHECK(minimizer.getCharmmContext() == ctx);

  apo_test::CheckApoCharmmError(
      [&]() { minimizer.setCharmmContext(ctx); },
      ApoCharmmErrorCode::InvalidArgument,
      "A CharmmContext object was already set for this CudaMinimizer.");
}

TEST_CASE("CudaSteepestDescentMinimizerLowersTheEnergy") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  const double initialEnergy = ComputeEnergy(ctx);
  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  const auto revision = ctx->getCoordinatesVelocitiesRevision();
  CHECK(minimizer.minimize(20) == MinimizationExitReason::STEP_LIMIT);

  // An integrator attached to the context starts its next run from the
  // minimized coordinates.
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  const std::vector<double4> finalCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  // The opposite charges attract, so the ions move closer, and the context
  // ends at the lowest energy that the minimizer evaluated.
  CHECK(Distance(finalCoordinates[0], finalCoordinates[1]) <
        Distance(initialCoordinates[0], initialCoordinates[1]));
  CHECK(ComputeEnergy(ctx) < initialEnergy);
}

TEST_CASE("CudaSteepestDescentMinimizerExitReasons") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  // From cycle 1 on, a tolerance that every cycle meets stops the
  // minimization.
  minimizer.setStepTolerance(1.0);
  CHECK(minimizer.minimize(10) == MinimizationExitReason::STEP_TOLERANCE);

  // A later test overrides an earlier one, as in CHARMM's STEEP2.
  minimizer.setGradientTolerance(1.0e6);
  CHECK(minimizer.minimize(10) == MinimizationExitReason::GRADIENT_TOLERANCE);

  minimizer.setEnergyTolerance(1.0e6);
  CHECK(minimizer.minimize(10) == MinimizationExitReason::ENERGY_TOLERANCE);

  CHECK(minimizer.minimize(1) == MinimizationExitReason::STEP_LIMIT);

  minimizer.setStepTolerance(0.0);
  minimizer.setEnergyTolerance(0.0);
  CHECK(minimizer.minimize(10) == MinimizationExitReason::GRADIENT_TOLERANCE);
}

TEST_CASE("CudaMinimizerWallTimesCountCompletedCalls") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  minimizer.minimize(5);
  const double firstWallTime = minimizer.getMinimizationWallTime();
  CHECK(firstWallTime > 0.0);
  CHECK(minimizer.getTotalMinimizationWallTime() == firstWallTime);

  minimizer.minimize(5);
  const double secondWallTime = minimizer.getMinimizationWallTime();
  CHECK(secondWallTime > 0.0);
  CHECK(minimizer.getTotalMinimizationWallTime() ==
        Approx(firstWallTime + secondWallTime));

  // A call that fails counts nothing.
  apo_test::CheckApoCharmmError(
      [&]() { minimizer.minimize(0); }, ApoCharmmErrorCode::InvalidArgument,
      "Number of minimization steps must be positive; observed 0");
  CHECK(minimizer.getMinimizationWallTime() == secondWallTime);
  CHECK(minimizer.getTotalMinimizationWallTime() ==
        Approx(firstWallTime + secondWallTime));
}

TEST_CASE("CudaSteepestDescentMinimizerKeepsFixedAtomsInPlace") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");
  const int numAtoms = ctx->getNumAtoms();

  AtomSelection sodium(numAtoms);
  sodium.set(0);
  ctx->setFixedAtoms(sodium);

  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  CHECK(minimizer.minimize(10) == MinimizationExitReason::STEP_LIMIT);

  const std::vector<double4> finalCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CHECK(finalCoordinates[0].x == initialCoordinates[0].x);
  CHECK(finalCoordinates[0].y == initialCoordinates[0].y);
  CHECK(finalCoordinates[0].z == initialCoordinates[0].z);
  CHECK(((finalCoordinates[1].x != initialCoordinates[1].x) ||
         (finalCoordinates[1].y != initialCoordinates[1].y) ||
         (finalCoordinates[1].z != initialCoordinates[1].z)));

  AtomSelection both(numAtoms);
  both.set(0);
  both.set(1);
  ctx->setFixedAtoms(both);

  apo_test::CheckApoCharmmError([&]() { minimizer.minimize(10); },
                                ApoCharmmErrorCode::InvalidArgument,
                                "Minimization requires at least one free atom");
}

TEST_CASE("CudaSteepestDescentMinimizerKeepsWaterRigid") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd");
  REQUIRE(ctx->usingHolonomicConstraints());

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  CHECK(minimizer.minimize(5) == MinimizationExitReason::STEP_LIMIT);

  const std::vector<double4> coordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
  const std::vector<int4> &waters =
      ctx->getPsf()->getWaterMolecules().getHostArray();
  REQUIRE(!waters.empty());

  // Every evaluated point satisfies the constraints, so the final one does:
  // TIP3P's 0.9572 A O-H and 1.5139 A H-H bonds.
  for (std::size_t i = 0; i < waters.size(); i++) {
    INFO("water: " << i);
    const int4 water = waters[i];
    CHECK(Distance(coordinates[water.x], coordinates[water.y]) ==
          Approx(0.9572).margin(1.0e-6));
    CHECK(Distance(coordinates[water.x], coordinates[water.z]) ==
          Approx(0.9572).margin(1.0e-6));
    CHECK(Distance(coordinates[water.y], coordinates[water.z]) ==
          Approx(1.5139).margin(1.0e-6));
  }
}

TEST_CASE("CudaSteepestDescentMinimizerConstrainsPartlyFixedWater") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd");

  // CHARMM's SHAKE moves the hydrogens of a water whose oxygen is fixed,
  // which the integrators' SETTLE cannot do.
  AtomSelection oxygen(ctx->getNumAtoms());
  oxygen.set(0);
  ctx->setFixedAtoms(oxygen);

  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  CHECK(minimizer.minimize(5) == MinimizationExitReason::STEP_LIMIT);

  const std::vector<double4> coordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CHECK(coordinates[0].x == initialCoordinates[0].x);
  CHECK(coordinates[0].y == initialCoordinates[0].y);
  CHECK(coordinates[0].z == initialCoordinates[0].z);
  CHECK(Distance(coordinates[0], coordinates[1]) ==
        Approx(0.9572).margin(1.0e-6));
  CHECK(Distance(coordinates[0], coordinates[2]) ==
        Approx(0.9572).margin(1.0e-6));
  CHECK(Distance(coordinates[1], coordinates[2]) ==
        Approx(1.5139).margin(1.0e-6));
}

TEST_CASE("CudaSteepestDescentMinimizerWritesCharmmOutput") {
  const std::filesystem::path path = "tmp_cuda_minimizer.out";
  apo_test::RemoveIfExists(path);

  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  CudaSteepestDescentMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(5);
  minimizer.setOutputFile(path);
  CHECK(minimizer.getOutputFile() == path);

  CHECK(minimizer.minimize(10) == MinimizationExitReason::STEP_LIMIT);

  const std::string output = apo_test::ReadTextFile(path);

  // STEEPD's request and settings come first, then the first MINI table.
  const std::string start =
      "\n\n STEEPD> An energy minimization has been requested.\n\n"
      " NSTEP  =           10   NPRINT =            5\n"
      " STEP   =    0.0200000   TOLFUN =    0.0000000\n"
      " TOLGRD =    0.0000000   TOLSTP =    0.0000000\n\n"
      "MINI MIN: Cycle      ENERgy      Delta-E         GRMS    Step-size\n";
  CHECK(output.compare(0, start.size(), start) == 0);
  CHECK(output.find("\n STEEPD> Minimization exiting with number of steps "
                    "limit (        10) exceeded.\n\n"
                    "STPD MIN: Cycle      ENERgy      Delta-E         GRMS"
                    "    Step-size\n") != std::string::npos);

  std::vector<std::string> miniLines;
  std::vector<std::string> stpdLines;
  std::istringstream input(output);
  for (std::string line; std::getline(input, line);) {
    if (line.compare(0, 5, "MINI>") == 0)
      miniLines.push_back(line);
    if (line.compare(0, 5, "STPD>") == 0)
      stpdLines.push_back(line);
  }

  REQUIRE(miniLines.size() == 3);
  REQUIRE(stpdLines.size() == 1);
  CHECK(miniLines[0].compare(0, 14, "MINI>        0") == 0);
  CHECK(miniLines[1].compare(0, 14, "MINI>        5") == 0);
  CHECK(miniLines[2].compare(0, 14, "MINI>       10") == 0);
  CHECK(stpdLines[0].compare(0, 14, "STPD>       10") == 0);

  // The first table has no previous energy, and it shows the initial step.
  CHECK(miniLines[0].substr(27, 13) == "      0.00000");
  CHECK(miniLines[0].substr(53, 13) == "      0.02000");

  // The final table shows the last evaluation, cycle 10, which the last MINI
  // table showed too, so PRINTE repeats its energy, Delta-E, and GRMS.
  CHECK(stpdLines[0].substr(14, 39) == miniLines[2].substr(14, 39));

  // A print frequency above the number of cycles writes only the final table,
  // appended to the same file.
  minimizer.setPrintFrequency(20);
  CHECK(minimizer.minimize(10) == MinimizationExitReason::STEP_LIMIT);

  const std::string appended = apo_test::ReadTextFile(path);
  CHECK(appended.compare(0, output.size(), output) == 0);
  CHECK(appended.compare(output.size(), 9, "STPD MIN:") == 0);

  minimizer.setOutputFile(std::filesystem::path());
  CHECK(minimizer.getOutputFile().empty());

  apo_test::RemoveIfExists(path);
}

TEST_CASE("CudaABNRMinimizerLowersTheEnergy") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  const double initialEnergy = ComputeEnergy(ctx);
  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CudaABNRMinimizer minimizer;
  CHECK(minimizer.getStepSize() == 0.02);
  CHECK(minimizer.getPrintFrequency() == 10);

  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  CHECK(minimizer.minimize(5) == MinimizationExitReason::STEP_LIMIT);

  const std::vector<double4> finalCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CHECK(Distance(finalCoordinates[0], finalCoordinates[1]) <
        Distance(initialCoordinates[0], initialCoordinates[1]));
  CHECK(ComputeEnergy(ctx) < initialEnergy);
}

TEST_CASE("CudaABNRMinimizerExitReasons") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  CudaABNRMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  // The tests follow every trial evaluation, the first one included.
  minimizer.setEnergyTolerance(1.0e6);
  CHECK(minimizer.minimize(10) == MinimizationExitReason::ENERGY_TOLERANCE);

  // A later test overrides an earlier one, as in CHARMM's ABNER2.
  minimizer.setGradientTolerance(1.0e6);
  CHECK(minimizer.minimize(10) == MinimizationExitReason::GRADIENT_TOLERANCE);

  minimizer.setEnergyTolerance(0.0);
  minimizer.setGradientTolerance(0.0);
  CHECK(minimizer.minimize(1) == MinimizationExitReason::STEP_LIMIT);
}

TEST_CASE("CudaABNRMinimizerKeepsFixedAtomsInPlace") {
  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  AtomSelection sodium(ctx->getNumAtoms());
  sodium.set(0);
  ctx->setFixedAtoms(sodium);

  const std::vector<double4> initialCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CudaABNRMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  CHECK(minimizer.minimize(5) == MinimizationExitReason::STEP_LIMIT);

  const std::vector<double4> finalCoordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());

  CHECK(finalCoordinates[0].x == initialCoordinates[0].x);
  CHECK(finalCoordinates[0].y == initialCoordinates[0].y);
  CHECK(finalCoordinates[0].z == initialCoordinates[0].z);
  CHECK(((finalCoordinates[1].x != initialCoordinates[1].x) ||
         (finalCoordinates[1].y != initialCoordinates[1].y) ||
         (finalCoordinates[1].z != initialCoordinates[1].z)));
}

TEST_CASE("CudaABNRMinimizerKeepsWaterRigid") {
  auto ctx = CreateContext("waterbox.psf", "waterbox.crd");
  REQUIRE(ctx->usingHolonomicConstraints());

  CudaABNRMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(0);

  CHECK(minimizer.minimize(5) == MinimizationExitReason::STEP_LIMIT);

  const std::vector<double4> coordinates =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
  const std::vector<int4> &waters =
      ctx->getPsf()->getWaterMolecules().getHostArray();
  REQUIRE(!waters.empty());

  for (std::size_t i = 0; i < waters.size(); i++) {
    INFO("water: " << i);
    const int4 water = waters[i];
    CHECK(Distance(coordinates[water.x], coordinates[water.y]) ==
          Approx(0.9572).margin(1.0e-6));
    CHECK(Distance(coordinates[water.x], coordinates[water.z]) ==
          Approx(0.9572).margin(1.0e-6));
    CHECK(Distance(coordinates[water.y], coordinates[water.z]) ==
          Approx(1.5139).margin(1.0e-6));
  }
}

TEST_CASE("CudaABNRMinimizerWritesCharmmOutput") {
  const std::filesystem::path path = "tmp_cuda_abnr_minimizer.out";
  apo_test::RemoveIfExists(path);

  auto ctx = CreateContext("nacl_pair.psf", "nacl_pair.cor");

  CudaABNRMinimizer minimizer;
  minimizer.setCharmmContext(ctx);
  minimizer.setPrintFrequency(2);
  minimizer.setOutputFile(path);

  CHECK(minimizer.minimize(4) == MinimizationExitReason::STEP_LIMIT);

  const std::string output = apo_test::ReadTextFile(path);

  // ABNER's request and settings come first, then the first MINI table.
  const std::string start =
      "\n\n ABNER> An energy minimization has been requested.\n\n"
      " EIGRNG =    0.0005000   MINDIM =            5\n"
      " NPRINT =            2   NSTEP  =            4\n"
      " PSTRCT =    0.0000000   SDSTP  =    0.0200000\n"
      " STPLIM =    1.0000000   STRICT =    0.1000000\n"
      " TOLFUN =    0.0000000   TOLGRD =    0.0000000\n"
      " TOLITR =          100   TOLSTP =    0.0000000\n"
      " FMEM   =    0.0000000\n"
      "MINI MIN: Cycle      ENERgy      Delta-E         GRMS    Step-size\n";
  CHECK(output.compare(0, start.size(), start) == 0);
  CHECK(output.find("\n ABNER> Minimization exiting with number of steps "
                    "limit (    4) exceeded.\n\n"
                    "ABNR MIN: Cycle      ENERgy      Delta-E         GRMS"
                    "    Step-size\n") != std::string::npos);

  std::vector<std::string> miniLines;
  std::vector<std::string> abnrLines;
  std::istringstream input(output);
  for (std::string line; std::getline(input, line);) {
    if (line.compare(0, 5, "MINI>") == 0)
      miniLines.push_back(line);
    if (line.compare(0, 5, "ABNR>") == 0)
      abnrLines.push_back(line);
  }

  REQUIRE(miniLines.size() == 3);
  REQUIRE(abnrLines.size() == 1);
  CHECK(miniLines[0].compare(0, 14, "MINI>        0") == 0);
  CHECK(miniLines[1].compare(0, 14, "MINI>        2") == 0);
  CHECK(miniLines[2].compare(0, 14, "MINI>        4") == 0);
  CHECK(abnrLines[0].compare(0, 14, "ABNR>        4") == 0);

  // CHARMM prints a step size of zero for the starting point.
  CHECK(miniLines[0].substr(53, 13) == "      0.00000");

  // The final table shows the last evaluation, which the last MINI table
  // showed too.
  CHECK(abnrLines[0].substr(14, 39) == miniLines[2].substr(14, 39));

  // A step size below ten times the step tolerance is raised, with ABNER2's
  // message, which appears whatever the print frequency.
  minimizer.setOutputFile(path);
  minimizer.setPrintFrequency(0);
  minimizer.setStepTolerance(0.01);
  CHECK(minimizer.minimize(1) == MinimizationExitReason::STEP_LIMIT);

  const std::string raised =
      " ABNER2> The SD step is being increased to 10.0 * TOLSTP. The old SD "
      "step =  0.2000E-01 and TOLSTP =  0.1000E-01\n"
      "ABNR MIN:";
  CHECK(apo_test::ReadTextFile(path).compare(0, raised.size(), raised) == 0);

  minimizer.setOutputFile(std::filesystem::path());
  apo_test::RemoveIfExists(path);
}
