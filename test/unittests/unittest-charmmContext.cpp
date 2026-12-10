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
#include "ForceManager.h"
#include "PBC.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <streambuf>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr double TOLERANCE = 0.0;

const std::vector<double> BOX_DIMENSIONS = {40.0, 41.0, 42.0};

class CoutCapture {
public:
  CoutCapture(void) : m_PreviousBuffer(std::cout.rdbuf(m_Output.rdbuf())) {}

  ~CoutCapture(void) noexcept { std::cout.rdbuf(m_PreviousBuffer); }

  CoutCapture(const CoutCapture &) = delete;
  CoutCapture &operator=(const CoutCapture &) = delete;

  std::string str(void) const { return m_Output.str(); }

private:
  std::ostringstream m_Output;
  std::streambuf *m_PreviousBuffer;
};

} // namespace

TEST_CASE("CharmmContextForceManagerConstructorMirrorsBackendState") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(BOX_DIMENSIONS);

  auto ctx = std::make_shared<CharmmContext>(fm);

  CHECK(ctx->getForceManager() == fm);
  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);

  apo_test::CheckVectorsClose<double>("CharmmContext box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  apo_test::CheckVectorsClose<double>("ForceManager box dimensions",
                                      fm->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  CHECK(ctx->getPeriodicBoundaryCondition() ==
        fm->getPeriodicBoundaryCondition());

  CHECK(fm->isInitialized() == true);
}

TEST_CASE("CharmmContextStagedStateConfiguresForceManagerOnAttach") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>();
  ctx->setPsf(psf);
  ctx->setPrm(prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setPeriodicBoundaryCondition(PBC::P21);

  auto fm = std::make_shared<ForceManager>();
  ctx->setForceManager(fm);

  CHECK(ctx->getForceManager() == fm);

  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);
  CHECK(fm->getPsf() == psf);
  CHECK(fm->getPrm() == prm);

  apo_test::CheckVectorsClose<double>("CharmmContext staged box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  apo_test::CheckVectorsClose<double>("ForceManager staged box dimensions",
                                      fm->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  CHECK(ctx->getPeriodicBoundaryCondition() == PBC::P21);
  CHECK(fm->getPeriodicBoundaryCondition() == PBC::P21);
}

TEST_CASE("CharmmContextStagedStateCanLoadCoordinatesAfterBackendInitialize") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>();
  ctx->setPsf(psf);
  ctx->setPrm(prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setPeriodicBoundaryCondition(PBC::P1);

  auto fm = std::make_shared<ForceManager>();
  ctx->setForceManager(fm);

  CHECK(fm->isInitialized() == true);

  CHECK_NOTHROW(ctx->setCoordinates(crd));

  CHECK(ctx->getNumAtoms() == psf->getNumAtoms());

  auto &coordinatesCharges = ctx->getCoordinatesChargesDP();
  auto &velocitiesInverseMasses = ctx->getVelocitiesInverseMasses();

  CHECK(coordinatesCharges.size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));
  CHECK(velocitiesInverseMasses.size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));

  coordinatesCharges.transferFromDevice();
  velocitiesInverseMasses.transferFromDevice();

  const std::vector<double> charges = psf->getCharges();
  const std::vector<double> masses = psf->getMasses();

  REQUIRE(charges.empty() == false);
  REQUIRE(masses.empty() == false);

  CHECK(coordinatesCharges[0].w == Approx(charges[0]).margin(TOLERANCE));
  CHECK(velocitiesInverseMasses[0].w ==
        Approx(1.0 / masses[0]).margin(TOLERANCE));
}

TEST_CASE("CharmmContextRejectsInvalidPeriodicBoundaryConditions") {
  CharmmContext context;

  apo_test::CheckApoCharmmError(
      [&context](void) { context.setPeriodicBoundaryCondition(PBC::UNSET); },
      ApoCharmmErrorCode::InvalidArgument,
      "Periodic boundary condition must be PBC::P1 or PBC::P21; observed 0");
  CHECK(context.getPeriodicBoundaryCondition() == PBC::P1);

  apo_test::CheckApoCharmmError(
      [&context](void) {
        context.setPeriodicBoundaryCondition(static_cast<PBC>(99));
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Periodic boundary condition must be PBC::P1 or PBC::P21; observed 99");
  CHECK(context.getPeriodicBoundaryCondition() == PBC::P1);
}

TEST_CASE("CharmmContextRejectsInvalidStagedBoxDimensions") {
  CharmmContext ctx;

  const std::string message =
      "Box dimensions must contain exactly 3 finite positive values; observed ";

  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument, message + "(40.000000, 40.000000)");
  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, 40.0, 40.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument,
      message + "(40.000000, 40.000000, 40.000000, 40.000000)");
  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, 0.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument,
      message + "(40.000000, 0.000000, 40.000000)");
  apo_test::CheckApoCharmmError(
      [&ctx](void) { ctx.setBoxDimensions({40.0, -1.0, 40.0}); },
      ApoCharmmErrorCode::InvalidArgument,
      message + "(40.000000, -1.000000, 40.000000)");

  for (const double value : {std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
    apo_test::CheckApoCharmmError(
        [&ctx, value](void) { ctx.setBoxDimensions({40.0, value, 40.0}); },
        ApoCharmmErrorCode::InvalidArgument,
        message + "(40.000000, " + std::to_string(value) + ", 40.000000)");
  }
}

TEST_CASE("CharmmContextOwnsExplicitCrystalType") {
  static_assert(std::is_copy_assignable<CharmmContext>::value,
                "Context retains memberwise copy assignment");

  CharmmContext context;
  CHECK(context.getCrystalType() == CRYSTAL::UNSET);
  apo_test::CheckApoCharmmError(
      [&context](void) { context.requireCrystalBox(); },
      ApoCharmmErrorCode::NotInitialized,
      "Crystal type must be configured before this operation");
  for (const CRYSTAL type : {CRYSTAL::UNSET, static_cast<CRYSTAL>(99)}) {
    apo_test::CheckApoCharmmError(
        [&context, type](void) { context.setCrystalType(type); },
        ApoCharmmErrorCode::InvalidArgument,
        "Crystal type must be CRYSTAL::CUBIC, CRYSTAL::TETRAGONAL, or "
        "CRYSTAL::ORTHORHOMBIC; observed " +
            std::to_string(static_cast<int>(type)));
  }

  context.setCrystalType(CRYSTAL::CUBIC);
  CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
  apo_test::CheckApoCharmmError(
      [&context](void) { context.requireCrystalBox(); },
      ApoCharmmErrorCode::NotInitialized,
      "Crystal box requires exactly 3 finite positive dimensions; observed "
      "none");

  context.setBoxDimensions({40.0, 40.0, 40.0});
  CHECK_NOTHROW(context.requireCrystalBox());
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::CUBIC));
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::ORTHORHOMBIC));
  CHECK(context.getCrystalType() == CRYSTAL::ORTHORHOMBIC);
  CHECK((context.getBoxDimensions() == std::vector<double>{40.0, 40.0, 40.0}));
  CHECK_NOTHROW(context.setCrystalType(CRYSTAL::ORTHORHOMBIC));
  context.setBoxDimensions({40.0, 41.0, 42.0});
  apo_test::CheckApoCharmmError(
      [&context](void) { context.setCrystalType(CRYSTAL::CUBIC); },
      ApoCharmmErrorCode::InvalidArgument,
      "Box dimensions (40.000000, 41.000000, 42.000000) are incompatible with "
      "the "
      "cubic (X == Y == Z) crystal type");
  CHECK(context.getCrystalType() == CRYSTAL::ORTHORHOMBIC);
  CHECK((context.getBoxDimensions() == std::vector<double>{40.0, 41.0, 42.0}));
  apo_test::CheckApoCharmmError(
      [&context](void) { context.setCrystalType(CRYSTAL::UNSET); },
      ApoCharmmErrorCode::InvalidArgument,
      "Crystal type must be CRYSTAL::CUBIC, CRYSTAL::TETRAGONAL, or "
      "CRYSTAL::ORTHORHOMBIC; observed 0");
  CHECK(context.getCrystalType() == CRYSTAL::ORTHORHOMBIC);

  CharmmContext copied(context);
  CHECK(copied.getCrystalType() == CRYSTAL::ORTHORHOMBIC);
  CHECK_NOTHROW(copied.requireCrystalBox());
  CharmmContext assigned;
  assigned = context;
  CHECK(assigned.getCrystalType() == CRYSTAL::ORTHORHOMBIC);
  CHECK_NOTHROW(assigned.requireCrystalBox());
}

TEST_CASE("CharmmContextValidatesCrystalBoxCompatibility") {
  SECTION("SelectionAfterLengthsDoesNotInferType") {
    CharmmContext context;
    context.setBoxDimensions({40.0, 41.0, 42.0});
    CHECK(context.getCrystalType() == CRYSTAL::UNSET);
    apo_test::CheckApoCharmmError(
        [&context](void) { context.setCrystalType(CRYSTAL::CUBIC); },
        ApoCharmmErrorCode::InvalidArgument,
        "Box dimensions (40.000000, 41.000000, 42.000000) are incompatible "
        "with the cubic (X == Y == Z) crystal type");
    CHECK(context.getCrystalType() == CRYSTAL::UNSET);
    context.setCrystalType(CRYSTAL::ORTHORHOMBIC);
    CHECK_NOTHROW(context.requireCrystalBox());
  }

  SECTION("CubicAndTetragonalLengthUpdates") {
    for (const CRYSTAL type : {CRYSTAL::CUBIC, CRYSTAL::TETRAGONAL}) {
      CharmmContext context;
      context.setCrystalType(type);
      context.setBoxDimensions({40.0, 40.0, 40.0});
      const std::string crystal = (type == CRYSTAL::CUBIC)
                                      ? "cubic (X == Y == Z)"
                                      : "tetragonal (X == Y)";
      apo_test::CheckApoCharmmError(
          [&context]() { context.setBoxDimensions({40.0, 41.0, 40.0}); },
          ApoCharmmErrorCode::InvalidArgument,
          "Box dimensions (40.000000, 41.000000, 40.000000) are incompatible "
          "with the " +
              crystal + " crystal type");
      CHECK((context.getBoxDimensions() ==
             std::vector<double>{40.0, 40.0, 40.0}));
      if (type == CRYSTAL::CUBIC) {
        apo_test::CheckApoCharmmError(
            [&context]() { context.setBoxDimensions({40.0, 40.0, 42.0}); },
            ApoCharmmErrorCode::InvalidArgument,
            "Box dimensions (40.000000, 40.000000, 42.000000) are incompatible "
            "with the cubic (X == Y == Z) crystal type");
      } else {
        context.setBoxDimensions({40.0, 40.0, 42.0});
        CHECK_NOTHROW(context.requireCrystalBox());
      }
    }
  }

  SECTION("MutableAliasIsRevalidated") {
    CharmmContext context;
    context.setCrystalType(CRYSTAL::CUBIC);
    context.setBoxDimensions({40.0, 40.0, 40.0});
    context.getBoxDimensions()[1] = 41.0;
    apo_test::CheckApoCharmmError(
        [&context]() { context.requireCrystalBox(); },
        ApoCharmmErrorCode::InvalidArgument,
        "Box dimensions (40.000000, 41.000000, 40.000000) are incompatible "
        "with the cubic (X == Y == Z) crystal type");
    context.getBoxDimensions()[1] = std::numeric_limits<double>::infinity();
    apo_test::CheckApoCharmmError(
        [&context]() { context.requireCrystalBox(); },
        ApoCharmmErrorCode::NotInitialized,
        "Crystal box requires exactly 3 finite positive dimensions; observed "
        "(40.000000, " +
            std::to_string(std::numeric_limits<double>::infinity()) +
            ", 40.000000)");
  }

  SECTION("UnconfiguredManagerCanBeStaged") {
    auto manager = std::make_shared<ForceManager>();
    CharmmContext context;
    context.setCrystalType(CRYSTAL::CUBIC);
    CHECK_NOTHROW(context.setForceManager(manager));
    CHECK(context.getForceManager() == manager);
    CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
  }

  SECTION("ManagerImportCannotOverrideSelectedType") {
    auto manager = std::make_shared<ForceManager>();
    manager->setBoxDimensions({40.0, 41.0, 42.0});
    CharmmContext context;
    context.setCrystalType(CRYSTAL::CUBIC);
    apo_test::CheckApoCharmmError(
        [&context, &manager]() { context.setForceManager(manager); },
        ApoCharmmErrorCode::InvalidArgument,
        "Box dimensions (40.000000, 41.000000, 42.000000) are incompatible "
        "with the cubic (X == Y == Z) crystal type");
    CHECK(context.getForceManager() == nullptr);
    CHECK(context.getCrystalType() == CRYSTAL::CUBIC);
  }
}

TEST_CASE("ForceManagerContextBackPointerDoesNotOwnCharmmContext") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(BOX_DIMENSIONS);

  {
    auto ctx = std::make_shared<CharmmContext>(fm);
    ctx->setCoordinates(crd);

    CHECK(fm->hasCharmmContext() == true);
    CHECK(fm->getContext() == ctx);
  }

  CHECK(fm->hasCharmmContext() == false);
  CHECK(fm->getContext() == nullptr);
}

TEST_CASE("CharmmContextCanAttachForceManagerBeforeStagingState") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>();
  auto fm = std::make_shared<ForceManager>();

  ctx->setForceManager(fm);

  CHECK(fm->isInitialized() == false);

  ctx->setPsf(psf);
  CHECK(fm->isInitialized() == false);

  ctx->setPrm(prm);
  CHECK(fm->isInitialized() == false);

  ctx->setBoxDimensions(BOX_DIMENSIONS);

  CHECK(fm->isInitialized() == true);
  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);
  CHECK(fm->getPsf() == psf);
  CHECK(fm->getPrm() == prm);

  apo_test::CheckVectorsClose<double>("CharmmContext box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);
  apo_test::CheckVectorsClose<double>("ForceManager box dimensions",
                                      fm->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);
}

TEST_CASE("CharmmContextConstructsFromPsfAndParameters") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);

  REQUIRE(ctx->getForceManager() != nullptr);
  CHECK(ctx->getPsf() == psf);
  CHECK(ctx->getPrm() == prm);
  CHECK(ctx->getForceManager()->getPsf() == psf);
  CHECK(ctx->getForceManager()->getPrm() == prm);

  CHECK(ctx->getForceManager()->isInitialized() == false);

  ctx->setBoxDimensions(BOX_DIMENSIONS);

  CHECK(ctx->getForceManager()->isInitialized() == true);

  apo_test::CheckVectorsClose<double>("CharmmContext box dimensions",
                                      ctx->getBoxDimensions(), BOX_DIMENSIONS,
                                      TOLERANCE);

  apo_test::CheckVectorsClose<double>(
      "ForceManager box dimensions", ctx->getForceManager()->getBoxDimensions(),
      BOX_DIMENSIONS, TOLERANCE);

  ctx->setCoordinates(crd);

  CHECK(ctx->getNumAtoms() == psf->getNumAtoms());
  CHECK(ctx->getCoordinatesChargesDP().size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));
  CHECK(ctx->getVelocitiesInverseMasses().size() ==
        static_cast<std::size_t>(psf->getNumAtoms()));
}

TEST_CASE("CharmmContextConstructorsEnableHolonomicConstraints") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  const std::vector<double> boxDimensions = {50.0, 50.0, 50.0};

  const int numAtoms = psf->getNumAtoms();
  const int numWaters = static_cast<int>(psf->getWaterMolecules().size());
  const int numDegreesOfFreedom = 3 * numAtoms - 3 * numWaters;

  auto psfContext = std::make_shared<CharmmContext>(psf, prm);
  psfContext->setBoxDimensions(boxDimensions);

  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(boxDimensions);
  auto fmContext = std::make_shared<CharmmContext>(fm);

  auto stagedContext = std::make_shared<CharmmContext>();
  stagedContext->setPsf(psf);
  stagedContext->setPrm(prm);
  stagedContext->setBoxDimensions(boxDimensions);
  stagedContext->setForceManager(std::make_shared<ForceManager>());

  // Every constructor enables the constraints, so each context subtracts the
  // three constraints of every water.
  CHECK(psfContext->usingHolonomicConstraints() == true);
  CHECK(fmContext->usingHolonomicConstraints() == true);
  CHECK(stagedContext->usingHolonomicConstraints() == true);

  CHECK(psfContext->getNumDegreesOfFreedom() == numDegreesOfFreedom);
  CHECK(fmContext->getNumDegreesOfFreedom() == numDegreesOfFreedom);
  CHECK(stagedContext->getNumDegreesOfFreedom() == numDegreesOfFreedom);
}

TEST_CASE("CharmmContextForwardsForceManagerConfiguration") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  auto fm = ctx->getForceManager();

  ctx->setKappa(0.45f);
  ctx->setCutoff(9.0f);
  ctx->setCtonnb(7.5f);
  ctx->setCtofnb(8.5f);
  ctx->setFFTGrid(32, 34, 36);
  ctx->setPmeSplineOrder(6);
  ctx->setVdwType(VDW_DBEXP);

  CHECK(ctx->getKappa() == Approx(0.45f));
  CHECK(ctx->getCutoff() == Approx(9.0f));
  CHECK(ctx->getCtonnb() == Approx(7.5f));
  CHECK(ctx->getCtofnb() == Approx(8.5f));
  apo_test::CheckVectorsEqual<int>("context FFT grid", ctx->getFFTGrid(),
                                   std::vector<int>{32, 34, 36});
  CHECK(ctx->getPmeSplineOrder() == 6);
  CHECK(ctx->getVdwType() == VDW_DBEXP);

  CHECK(fm->getKappa() == Approx(0.45f));
  CHECK(fm->getCutoff() == Approx(9.0f));
  CHECK(fm->getCtonnb() == Approx(7.5f));
  CHECK(fm->getCtofnb() == Approx(8.5f));
  apo_test::CheckVectorsEqual<int>("context FFT grid", fm->getFFTGrid(),
                                   std::vector<int>{32, 34, 36});
  CHECK(fm->getPmeSplineOrder() == 6);
  CHECK(fm->getVdwType() == VDW_DBEXP);
}

TEST_CASE("CharmmContextPrintsCharmmStyleEnergyTable") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCoordinates(crd);

  std::string observedOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, true);
    observedOutput = capture.str();
  }

  const std::shared_ptr<ForceManager> fm = ctx->getForceManager();
  REQUIRE(fm != nullptr);

  const std::map<std::string, double> energyComponents =
      fm->getEnergyComponents();

  CHECK(energyComponents.size() == 16);

  CudaContainer<double> &potentialEnergy = fm->getPotentialEnergy();
  potentialEnergy.transferFromDevice();

  REQUIRE(potentialEnergy.size() == 1);
  const double totalEnergy = potentialEnergy[0];

  const double componentTotal =
      energyComponents.at("bond") + energyComponents.at("angle") +
      energyComponents.at("ureyb") + energyComponents.at("dihe") +
      energyComponents.at("imdihe") + energyComponents.at("cmap") +
      energyComponents.at("ewks") + energyComponents.at("ewse") +
      energyComponents.at("ewex") + energyComponents.at("elec") +
      energyComponents.at("vdw") + energyComponents.at("harm") +
      energyComponents.at("resd") + energyComponents.at("hmcm") +
      energyComponents.at("geo") + energyComponents.at("user");

  CHECK(totalEnergy == Approx(componentTotal).margin(1.0e-8));

  const std::shared_ptr<Force<double>> forces = fm->getForces();
  REQUIRE(forces != nullptr);

  const std::size_t numAtoms = static_cast<std::size_t>(ctx->getNumAtoms());

  std::vector<double> forceX(numAtoms);
  std::vector<double> forceY(numAtoms);
  std::vector<double> forceZ(numAtoms);

  forces->getXYZ(forceX.data(), forceY.data(), forceZ.data());

  double squaredGradientNorm = 0.0;
  for (std::size_t i = 0; i < numAtoms; i++) {
    squaredGradientNorm +=
        forceX[i] * forceX[i] + forceY[i] * forceY[i] + forceZ[i] * forceZ[i];
  }

  const double gradientRms =
      std::sqrt(squaredGradientNorm / static_cast<double>(numAtoms));

  const auto component =
      [&energyComponents](const std::string &name) -> double {
    return energyComponents.at(name);
  };

  std::ostringstream expectedOutput;

  // The ions have no bonded or CMAP terms, so, as in CHARMM, the table has no
  // INTERN or CROSS line.
  expectedOutput << "ENER ENR:  Eval#     ENERgy      Delta-E         GRMS\n"
                 << "ENER EXTERN:        VDWaals         ELEC       HBONds"
                    "          ASP         USER\n"
                 << "ENER EWALD:          EWKSum       EWSElf       EWEXcl"
                    "       EWQCor       EWUTil\n"
                 << " ----------       ---------    ---------    ---------"
                    "    ---------    ---------\n";

  expectedOutput << std::fixed << std::setprecision(5) << std::right;

  expectedOutput << "ENER>" << std::setw(9) << 0 << std::setw(13) << totalEnergy
                 << std::setw(13) << 0.0 << std::setw(13) << gradientRms
                 << '\n';

  expectedOutput << std::left << std::setw(14) << "ENER EXTERN>" << std::right
                 << std::setw(13) << component("vdw") << std::setw(13)
                 << component("elec") << std::setw(13) << 0.0 << std::setw(13)
                 << 0.0 << std::setw(13) << component("user") << '\n';

  expectedOutput << std::left << std::setw(14) << "ENER EWALD>" << std::right
                 << std::setw(13) << component("ewks") << std::setw(13)
                 << component("ewse") << std::setw(13) << component("ewex")
                 << std::setw(13) << 0.0 << std::setw(13) << 0.0 << '\n';

  expectedOutput << " ----------       ---------    ---------    ---------"
                    "    ---------    ---------\n";

  CHECK(observedOutput == expectedOutput.str());
}

TEST_CASE("CharmmContextEnergyTableTracksPrintedEvaluations") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);
  ctx->setCoordinates(crd);

  std::string silentOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, false);
    silentOutput = capture.str();
  }

  CHECK(silentOutput.empty());

  std::string firstOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, true);
    firstOutput = capture.str();
  }

  CudaContainer<double> &potentialEnergy =
      ctx->getForceManager()->getPotentialEnergy();
  potentialEnergy.transferFromDevice();

  REQUIRE(potentialEnergy.size() == 1);
  const double firstEnergy = potentialEnergy[0];

  std::vector<double3> coordinates = crd->getCoordinatesDP();
  REQUIRE(coordinates.empty() == false);

  coordinates[0].x += 0.25;
  ctx->setCoordinates(coordinates);

  std::string secondOutput;
  {
    CoutCapture capture;
    ctx->calculatePotentialEnergy(false, true);
    secondOutput = capture.str();
  }

  potentialEnergy.transferFromDevice();
  const double secondEnergy = potentialEnergy[0];
  const double expectedDeltaEnergy = secondEnergy - firstEnergy;

  CHECK(std::abs(expectedDeltaEnergy) > 1.0e-6);

  std::istringstream firstTable(firstOutput);
  std::string firstRecordLine;

  // The record follows the header, whose lines depend on the nonzero terms.
  do {
    REQUIRE(static_cast<bool>(std::getline(firstTable, firstRecordLine)));
  } while (firstRecordLine.compare(0, 5, "ENER>") != 0);

  std::string firstTag;
  std::uint64_t firstEvaluation = 0;
  double printedFirstEnergy = 0.0;
  double firstDeltaEnergy = 0.0;
  double firstGradientRms = 0.0;

  std::istringstream firstRecord(firstRecordLine);
  REQUIRE(static_cast<bool>(firstRecord >> firstTag >> firstEvaluation >>
                            printedFirstEnergy >> firstDeltaEnergy >>
                            firstGradientRms));

  CHECK(firstTag == "ENER>");
  CHECK(firstEvaluation == 0);
  CHECK(printedFirstEnergy == Approx(firstEnergy).margin(1.0e-5));
  CHECK(firstDeltaEnergy == Approx(0.0).margin(1.0e-5));
  CHECK(std::isfinite(firstGradientRms));
  CHECK(firstGradientRms >= 0.0);

  std::istringstream secondTable(secondOutput);
  std::string secondRecordLine;

  // The record follows the header, whose lines depend on the nonzero terms.
  do {
    REQUIRE(static_cast<bool>(std::getline(secondTable, secondRecordLine)));
  } while (secondRecordLine.compare(0, 5, "ENER>") != 0);

  std::string secondTag;
  std::uint64_t secondEvaluation = 0;
  double printedSecondEnergy = 0.0;
  double secondDeltaEnergy = 0.0;
  double secondGradientRms = 0.0;

  std::istringstream secondRecord(secondRecordLine);
  REQUIRE(static_cast<bool>(secondRecord >> secondTag >> secondEvaluation >>
                            printedSecondEnergy >> secondDeltaEnergy >>
                            secondGradientRms));

  CHECK(secondTag == "ENER>");
  CHECK(secondEvaluation == 1);
  CHECK(printedSecondEnergy == Approx(secondEnergy).margin(1.0e-5));
  CHECK(secondDeltaEnergy == Approx(expectedDeltaEnergy).margin(1.0e-5));
  CHECK(std::isfinite(secondGradientRms));
  CHECK(secondGradientRms >= 0.0);
}

TEST_CASE("CharmmContextParameterReplacementRebuildsAffectedForceBackends") {
  auto originalParameters = std::make_shared<CharmmParameters>(
      apo_test::GetTopparDir() / "toppar_water_ions.str");
  auto replacementParameters =
      std::make_shared<CharmmParameters>(*originalParameters);

  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto forceManager = std::make_shared<ForceManager>(psf, originalParameters);
  forceManager->setBoxDimensions(BOX_DIMENSIONS);

  auto context = std::make_shared<CharmmContext>(forceManager);
  context->setCoordinates(crd);

  struct ForceEvaluation {
    std::vector<double> forces;
    std::map<std::string, double> energyComponents;
  };

  const auto captureForceEvaluation =
      [](const std::shared_ptr<CharmmContext> &testContext) -> ForceEvaluation {
    testContext->calculatePotentialEnergy(false, false);

    const std::shared_ptr<Force<double>> force = testContext->getForces();
    REQUIRE(force != nullptr);

    const std::shared_ptr<ForceManager> testForceManager =
        testContext->getForceManager();
    REQUIRE(testForceManager != nullptr);

    const std::size_t numAtoms =
        static_cast<std::size_t>(testContext->getNumAtoms());

    ForceEvaluation evaluation;
    evaluation.forces.resize(3 * numAtoms);

    force->getXYZ(evaluation.forces.data(), evaluation.forces.data() + numAtoms,
                  evaluation.forces.data() + 2 * numAtoms);

    evaluation.energyComponents = testForceManager->getEnergyComponents();

    return evaluation;
  };

  const ForceEvaluation expected = captureForceEvaluation(context);

  const std::shared_ptr<cudaStream_t> bondedStream =
      forceManager->getBondedStream();
  const std::shared_ptr<cudaStream_t> reciprocalStream =
      forceManager->getReciprocalStream();
  const std::shared_ptr<cudaStream_t> directStream =
      forceManager->getDirectStream();

  const std::shared_ptr<Force<long long int>> bondedForceValues =
      forceManager->getBondedForcevalues();
  const std::shared_ptr<Force<long long int>> reciprocalForceValues =
      forceManager->getReciprocalForcevalues();
  const std::shared_ptr<Force<long long int>> directForceValues =
      forceManager->getDirectForcevalues();

  context->setPrm(replacementParameters);

  // Parameter replacement defers backend reconstruction but does not make the
  // configured manager unavailable.
  CHECK(forceManager->isInitialized());
  CHECK(context->getPrm() == replacementParameters);
  CHECK(forceManager->getPrm() == replacementParameters);

  const ForceEvaluation observed = captureForceEvaluation(context);

  apo_test::CheckVectorsClose<double>("reconfigured force values",
                                      observed.forces, expected.forces, 1.0e-6);

  REQUIRE(observed.energyComponents.size() == expected.energyComponents.size());

  for (const auto &entry : expected.energyComponents) {
    INFO("Energy component: " << entry.first);

    REQUIRE(observed.energyComponents.count(entry.first) == 1);

    CHECK(observed.energyComponents.at(entry.first) ==
          Approx(entry.second).margin(1.0e-6));
  }

  // Backend objects were reconstructed, but manager-owned component resources
  // must retain their identities.
  CHECK(forceManager->getBondedStream() == bondedStream);
  CHECK(forceManager->getReciprocalStream() == reciprocalStream);
  CHECK(forceManager->getDirectStream() == directStream);

  CHECK(forceManager->getBondedForcevalues() == bondedForceValues);
  CHECK(forceManager->getReciprocalForcevalues() == reciprocalForceValues);
  CHECK(forceManager->getDirectForcevalues() == directForceValues);
}

TEST_CASE("CharmmContextFixesAtoms") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "waterbox.crd");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions({50.0, 50.0, 50.0});
  ctx->setCoordinates(crd);

  const int numAtoms = ctx->getNumAtoms();
  const int numWaters = static_cast<int>(psf->getWaterMolecules().size());

  // The context removes no global motion; the integrators do.
  CHECK(ctx->getNumFixedAtoms() == 0);
  CHECK(ctx->getFixedAtoms().getNumSelected() == 0);
  CHECK(ctx->getNumDegreesOfFreedom() == 3 * numAtoms - 3 * numWaters);

  AtomSelection firstWater(numAtoms);
  for (int i = 0; i < 3; i++)
    firstWater.set(i);

  const std::uint64_t revision = ctx->getFixedAtomsRevision();
  ctx->setFixedAtoms(firstWater);

  const std::vector<int> expectedFixedAtoms = {0, 1, 2};
  CHECK(ctx->getNumFixedAtoms() == 3);
  CHECK(ctx->getFixedAtoms().getAtomIndices() == expectedFixedAtoms);
  CHECK(ctx->getFixedAtomsRevision() > revision);

  // The fixed water's degrees of freedom and constraints no longer count.
  CHECK(ctx->getNumDegreesOfFreedom() ==
        3 * (numAtoms - 3) - 3 * (numWaters - 1));

  ctx->calculateForces(false, true, false);
  std::vector<double> forceX(static_cast<std::size_t>(numAtoms));
  std::vector<double> forceY(static_cast<std::size_t>(numAtoms));
  std::vector<double> forceZ(static_cast<std::size_t>(numAtoms));
  ctx->getForces()->getXYZ(forceX.data(), forceY.data(), forceZ.data());
  for (std::size_t i = 0; i < 3; i++) {
    CHECK(forceX[i] == 0.0);
    CHECK(forceY[i] == 0.0);
    CHECK(forceZ[i] == 0.0);
  }
  CHECK((forceX[3] != 0.0 || forceY[3] != 0.0 || forceZ[3] != 0.0));

  ctx->setRandomSeed(314159);
  ctx->assignVelocitiesAtTemperature(300.0);
  const std::vector<double4> velocities =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
  for (std::size_t i = 0; i < 3; i++) {
    CHECK(velocities[i].x == 0.0);
    CHECK(velocities[i].y == 0.0);
    CHECK(velocities[i].z == 0.0);
  }
  CHECK((velocities[3].x != 0.0 || velocities[3].y != 0.0 ||
         velocities[3].z != 0.0));

  apo_test::CheckApoCharmmError(
      [&]() { ctx->setFixedAtoms(AtomSelection(numAtoms + 1)); },
      ApoCharmmErrorCode::InvalidArgument,
      "Fixed-atom selection size mismatch; expected " +
          std::to_string(numAtoms) + " atoms, observed " +
          std::to_string(numAtoms + 1));

  // An empty selection frees every atom.
  ctx->setFixedAtoms(AtomSelection(numAtoms));
  CHECK(ctx->getNumFixedAtoms() == 0);
  CHECK(ctx->getNumDegreesOfFreedom() == 3 * numAtoms - 3 * numWaters);
}

TEST_CASE("CharmmContextStartsFromThePsfFixedAtoms") {
  const std::filesystem::path psfPath = "tmp_charmm_context_fixed_atoms.psf";

  // Give the sodium the IMOVE value of a fixed atom.
  std::string psfText =
      apo_test::ReadTextFile(apo_test::GetDataDir() / "nacl_pair.psf");
  const std::string freeSodium = "22.9898           0";
  const std::size_t position = psfText.find(freeSodium);
  REQUIRE(position != std::string::npos);
  psfText.replace(position, freeSodium.size(), "22.9898           1");
  apo_test::WriteTextFile(psfPath, psfText);

  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf = std::make_shared<CharmmPSF>(psfPath);
  apo_test::RemoveIfExists(psfPath);

  auto ctx = std::make_shared<CharmmContext>(psf, prm);

  CHECK(ctx->getNumFixedAtoms() == 1);
  CHECK(ctx->getFixedAtoms().contains(0) == true);
  CHECK(ctx->getFixedAtoms().contains(1) == false);
  CHECK(ctx->getNumDegreesOfFreedom() == 3);

  // A context built from a ForceManager starts from the same fixed atoms and
  // degree-of-freedom count.
  auto fm = std::make_shared<ForceManager>(psf, prm);
  fm->setBoxDimensions(BOX_DIMENSIONS);
  auto fmContext = std::make_shared<CharmmContext>(fm);

  CHECK(fmContext->getNumFixedAtoms() == 1);
  CHECK(fmContext->getFixedAtoms().contains(0) == true);
  CHECK(fmContext->getFixedAtoms().contains(1) == false);
  CHECK(fmContext->getNumDegreesOfFreedom() == 3);
}

TEST_CASE("CharmmContextWritesExtendedCoordinateCards") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);

  const std::filesystem::path path = "tmp_charmm_context_coordinates.crd";
  apo_test::RemoveIfExists(path);

  apo_test::CheckApoCharmmError(
      [&]() { ctx->writeCoordinates(path); },
      ApoCharmmErrorCode::NotInitialized,
      "Coordinates must be set before they are written");
  apo_test::CheckApoCharmmError([&]() { ctx->writeCoordinates(""); },
                                ApoCharmmErrorCode::InvalidArgument,
                                "Coordinate file path must not be empty");

  ctx->setCoordinates(crd);
  ctx->writeCoordinates(path);

  CHECK(apo_test::ReadTextFile(path) ==
        "* GENERATED BY APOCHARMM\n"
        "*\n"
        "         2  EXT\n"
        "         1         1  SOD       SOD             0.0000000000"
        "        0.0000000000        0.0000000000  NACL      1       "
        "        0.0000000000\n"
        "         2         2  CLA       CLA             2.8200000000"
        "        2.8200000000        2.8200000000  NACL      2       "
        "        0.0000000000\n");

  // CharmmCrd reads the file back.
  CharmmCrd written(path);
  REQUIRE(written.getNumAtoms() == 2);
  CHECK(written.getCoordinatesDP()[1].x == 2.82);
  CHECK(written.getCoordinatesDP()[1].y == 2.82);
  CHECK(written.getCoordinatesDP()[1].z == 2.82);

  apo_test::RemoveIfExists(path);
}

TEST_CASE("CharmmContextVelocityAssignmentsContinueTheRandomSequence") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setRandomSeed(314159);

  ctx->assignVelocitiesAtTemperature(300.0);
  const std::vector<double4> first =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());

  // A second assignment continues the sequence instead of repeating it.
  ctx->assignVelocitiesAtTemperature(300.0);
  const std::vector<double4> second =
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses());
  CHECK(second[0].x != first[0].x);

  // Setting the seed again restarts the sequence.
  ctx->setRandomSeed(314159);
  ctx->assignVelocitiesAtTemperature(300.0);
  apo_test::CheckVectorsClose<double4>(
      "velocities after the seed is set again",
      apo_test::CopyToHost<double4>(ctx->getVelocitiesInverseMasses()), first,
      TOLERANCE);
}

TEST_CASE("CharmmContextCountsCoordinateAndVelocityChanges") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);

  std::uint64_t revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->setCoordinates(crd);
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->setVelocities(std::vector<double>(6, 0.0));
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->assignVelocitiesAtTemperature(300.0);
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->markCoordinatesVelocitiesChanged();
  CHECK(ctx->getCoordinatesVelocitiesRevision() > revision);

  // Force evaluations and image centering are not changes.
  revision = ctx->getCoordinatesVelocitiesRevision();
  ctx->calculateForces(false, true, false);
  ctx->imageCentering();
  CHECK(ctx->getCoordinatesVelocitiesRevision() == revision);
}

TEST_CASE("CharmmContextImagesGroupsIntoTheBox") {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");

  auto ctx = std::make_shared<CharmmContext>(psf, prm);
  ctx->setBoxDimensions(BOX_DIMENSIONS);

  // Each ion is its own group. The sodium lies beyond half of the X box
  // length, so it moves by one box length; the chloride stays.
  ctx->setCoordinates(std::vector<double>{24.0, 0.0, 0.0, 2.82, 2.82, 2.82});
  ctx->imageCentering();

  const std::vector<double4> coordinatesDP =
      apo_test::CopyToHost<double4>(ctx->getCoordinatesChargesDP());
  const std::vector<float4> coordinatesSP =
      apo_test::CopyToHost<float4>(ctx->getCoordinatesChargesSP());

  CHECK(coordinatesDP[0].x == -16.0);
  CHECK(coordinatesDP[1].x == 2.82);
  CHECK(coordinatesSP[0].x == -16.0f);
  CHECK(coordinatesSP[1].x == 2.82f);
}

TEST_CASE("CharmmContextsOnTwoGpusShareOnePsf") {
  int numDevices = 0;
  cudaCheck(cudaGetDeviceCount(&numDevices));
  if (numDevices < 2) {
    APOCHARMM_WARN("CharmmContextsOnTwoGpusShareOnePsf needs two visible "
                   "GPUs; observed " +
                   std::to_string(numDevices) + ", so it is skipped");
    return;
  }

  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "waterbox.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "waterbox.crd");

  int startingDevice = 0;
  cudaCheck(cudaGetDevice(&startingDevice));

  // A context runs on the device that is current when it is built, and each
  // one is released before the next device becomes current. Setting the
  // coordinates images the groups on that device.
  std::vector<double> energies;
  for (const int device : {0, 1}) {
    cudaCheck(cudaSetDevice(device));

    auto ctx = std::make_shared<CharmmContext>(psf, prm);
    ctx->setBoxDimensions({50.0, 50.0, 50.0});
    ctx->setCoordinates(crd);
    ctx->calculatePotentialEnergy(false, false);
    energies.push_back(apo_test::CopyScalarToHost(ctx->getPotentialEnergy()));
  }

  cudaCheck(cudaSetDevice(startingDevice));

  CHECK(energies[1] == Approx(energies[0]));
}
