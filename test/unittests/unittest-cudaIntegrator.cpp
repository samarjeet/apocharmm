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
#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "CudaIntegrator.h"
#include "CudaLeapFrogIntegrator.h"
#include "CudaVelocityVerletIntegrator.h"
#include "ForceManager.h"
#include "Subscriber.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector_functions.h>

namespace {

constexpr int RANDOM_SEED = 314159;
constexpr double TIME_STEP = 0.002;
constexpr double TEMPERATURE = 300.0;

class CudaIntegratorProbe final : public CudaIntegrator {
public:
  // Propagation needs a center-of-mass interval; the probe removes nothing.
  explicit CudaIntegratorProbe(const double timeStep)
      : CudaIntegrator(timeStep) {
    this->setRemoveCenterOfMassFrequency(1000);
  }

  int getInitializeCount(void) const { return m_InitializeCount; }

  int getPropagateOneStepCount(void) const { return m_PropagateOneStepCount; }

  int getRunStartPressureCount(void) const { return m_RunStartPressureCount; }

  int getRunStartEnergyCount(void) const { return m_RunStartEnergyCount; }

  void setCompletedStepForTest(const unsigned long long int step) {
    m_TotNumSteps = step;
    return;
  }

public:
  int failOnAttempt = 0;
  unsigned long long int restartCompletedSteps = 0;
  std::vector<unsigned long long int> completedBeforeStep;
  std::vector<bool> energiesDue;
  std::vector<bool> pressureDue;

protected:
  void initializeImpl(void) override {
    m_InitializeCount++;
    return;
  }

  void initializeFromRestartFileImpl(
      const std::filesystem::path &rstFilePath) override {
    static_cast<void>(rstFilePath);
    m_TotNumSteps = restartCompletedSteps;
    return;
  }

  void propagateOneStepImpl(void) override {
    completedBeforeStep.push_back(this->getTotNumSteps());
    energiesDue.push_back(this->areEnergiesDueAfterStep());
    pressureDue.push_back(this->isPressureDueAfterStep());
    if (failOnAttempt == m_PropagateOneStepCount + 1) {
      APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                      "Deliberate propagation failure");
    }
    m_PropagateOneStepCount++;
    return;
  }

  void computeRunStartState(const bool energiesNeeded,
                            const bool pressureNeeded) override {
    if (energiesNeeded)
      m_RunStartEnergyCount++;
    if (pressureNeeded)
      m_RunStartPressureCount++;
    return;
  }

private:
  int m_InitializeCount = 0;
  int m_PropagateOneStepCount = 0;
  int m_RunStartPressureCount = 0;
  int m_RunStartEnergyCount = 0;
};

class CudaIntegratorPartialProbe final : public CudaIntegrator {
public:
  using CudaIntegrator::CudaIntegrator;

protected:
  void initializeImpl(void) override { return; }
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

class CountingSubscriber : public Subscriber {
public:
  explicit CountingSubscriber(const int reportFrequency) : Subscriber() {
    this->setReportFrequency(reportFrequency);
  }

  void onPropagationStart(const unsigned long long int startStep,
                          const int numSteps) override {
    startSteps.push_back(startStep);
    requestedLengths.push_back(numSteps);
    if (failOnStart) {
      APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                      "Deliberate subscriber start failure");
    }
    return;
  }

  bool needsEnergies(void) const override { return needsEnergiesFlag; }

  bool needsPressure(void) const override { return needsPressureFlag; }

  void update(void) override {
    updateCount++;
    completedSteps.push_back(m_Integrator->getTotNumSteps());
    if (failOnUpdate) {
      APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                      "Deliberate subscriber update failure");
    }
    return;
  }

  void onPropagationEnd(void) override {
    endSteps.push_back(m_Integrator->getTotNumSteps());
    return;
  }

  int updateCount = 0;
  bool failOnStart = false;
  bool failOnUpdate = false;
  bool needsEnergiesFlag = false;
  bool needsPressureFlag = false;
  std::vector<unsigned long long int> startSteps;
  std::vector<unsigned long long int> completedSteps;
  std::vector<unsigned long long int> endSteps;
  std::vector<int> requestedLengths;
};

} // namespace

TEST_CASE("CudaIntegratorBaseConstructionAndTimeStep") {
  SECTION("DefaultConstructor") {
    CudaIntegrator integrator;

    CHECK(integrator.getTimeStep() == Approx(0.0));
    CHECK(integrator.getCharmmContext() == nullptr);
    CHECK(integrator.getSubscribers().empty() == true);
    CHECK(integrator.getCurrentPropagatedStep() == 0);
    CHECK(integrator.getTotNumSteps() == 0);
    CHECK(integrator.getNumSteps() == 0);
    CHECK(integrator.getNonbondedListUpdateFrequency() == -1);
    CHECK(integrator.getImageUpdateFrequency() == 50);
    CHECK(integrator.getRemoveCenterOfMassFrequency() == 0);
    CHECK(integrator.getPressureFrequency() == 0);
    CHECK(integrator.getEnergyChangeTolerance() == 0.0);
    CHECK(integrator.getReferenceTemperature() == Approx(298.15));
    CHECK(integrator.usingLegacyTemperature() == false);
    CHECK(integrator.getNumDegreesOfFreedom() == 0);
    CHECK(integrator.getAverageTemperatureWindowSize() == 0);
    CHECK(integrator.getAveragePressureWindowSize() == 0);
    CHECK(std::string(integrator.getIntegratorName()) == "CudaIntegrator");
    CHECK(integrator.getPropagationWallTime() == 0.0);
    CHECK(integrator.getTotalPropagationWallTime() == 0.0);
  }

  SECTION("TimeStepConstructor") {
    CudaIntegrator integrator(TIME_STEP);

    CHECK(integrator.getTimeStep() == Approx(TIME_STEP));
  }

  SECTION("SetTimeStep") {
    CudaIntegrator integrator;

    integrator.setTimeStep(TIME_STEP);
    CHECK(integrator.getTimeStep() == Approx(TIME_STEP));

    integrator.setTimeStep(0.001);
    CHECK(integrator.getTimeStep() == Approx(0.001));
  }

  SECTION("RejectsInvalidTimeStep") {
    const double infinity = std::numeric_limits<double>::infinity();

    apo_test::CheckApoCharmmError(
        []() { static_cast<void>(CudaIntegrator(0.0)); },
        ApoCharmmErrorCode::InvalidArgument,
        "Time step must be positive; observed 0.000000");

    apo_test::CheckApoCharmmError(
        [infinity]() { static_cast<void>(CudaIntegrator(infinity)); },
        ApoCharmmErrorCode::InvalidArgument,
        "Time step must be finite; observed " + std::to_string(infinity));

    CudaIntegrator integrator;

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setTimeStep(0.0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Time step must be positive; observed 0.000000");

    apo_test::CheckApoCharmmError([&]() { integrator.setTimeStep(infinity); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Time step must be finite; observed " +
                                      std::to_string(infinity));
  }

  SECTION("ValidatesFrequencies") {
    CudaIntegrator integrator;

    CHECK_NOTHROW(integrator.setNonbondedListUpdateFrequency(5));
    CHECK_NOTHROW(integrator.setImageUpdateFrequency(-1));
    CHECK_NOTHROW(integrator.setRemoveCenterOfMassFrequency(100));
    CHECK_NOTHROW(integrator.setPressureFrequency(0));
    CHECK_NOTHROW(integrator.setPressureFrequency(4));

    CHECK(integrator.getNonbondedListUpdateFrequency() == 5);
    CHECK(integrator.getImageUpdateFrequency() == -1);
    CHECK(integrator.getRemoveCenterOfMassFrequency() == 100);
    CHECK(integrator.getPressureFrequency() == 4);

    // A negative interval selects the heuristic, and zero turns removal off.
    CHECK_NOTHROW(integrator.setNonbondedListUpdateFrequency(-2));
    CHECK_NOTHROW(integrator.setRemoveCenterOfMassFrequency(0));
    CHECK(integrator.getNonbondedListUpdateFrequency() == -2);
    CHECK(integrator.getRemoveCenterOfMassFrequency() == 0);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setNonbondedListUpdateFrequency(0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Nonbonded-list update frequency must be nonzero; observed 0");

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setImageUpdateFrequency(0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Image update frequency must be nonzero; observed 0");

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setRemoveCenterOfMassFrequency(-1); },
        ApoCharmmErrorCode::InvalidArgument,
        "Center-of-mass removal frequency must be non-negative; observed -1");

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setPressureFrequency(-1); },
        ApoCharmmErrorCode::InvalidArgument,
        "Pressure frequency must be non-negative; observed -1");

    CHECK(integrator.getPressureFrequency() == 4);
  }

  SECTION("ValidatesEnergyChangeTolerance") {
    CudaIntegrator integrator;

    CHECK_NOTHROW(integrator.setEnergyChangeTolerance(20.0));
    CHECK(integrator.getEnergyChangeTolerance() == 20.0);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setEnergyChangeTolerance(-1.0); },
        ApoCharmmErrorCode::InvalidArgument,
        "Energy-change tolerance must be non-negative; observed -1.000000");

    const double infinity = std::numeric_limits<double>::infinity();
    apo_test::CheckApoCharmmError(
        [&]() { integrator.setEnergyChangeTolerance(infinity); },
        ApoCharmmErrorCode::InvalidArgument,
        "Energy-change tolerance must be finite; observed " +
            std::to_string(infinity));

    CHECK(integrator.getEnergyChangeTolerance() == 20.0);
  }

  SECTION("NamesTheIntegratorClass") {
    CudaLeapFrogIntegrator leapFrog(TIME_STEP);
    CudaVelocityVerletIntegrator velocityVerlet(TIME_STEP);

    // The name comes from the concrete class, also through the base.
    const CudaIntegrator &leapFrogBase = leapFrog;
    const CudaIntegrator &velocityVerletBase = velocityVerlet;
    CHECK(std::string(leapFrogBase.getIntegratorName()) ==
          "CudaLeapFrogIntegrator");
    CHECK(std::string(velocityVerletBase.getIntegratorName()) ==
          "CudaVelocityVerletIntegrator");
  }
}

TEST_CASE("CudaIntegratorBaseInvalidOperations") {
  CudaIntegrator integrator(TIME_STEP);

  SECTION("InitializeRequiresContext") {
    apo_test::CheckApoCharmmError(
        [&]() { integrator.initialize(); }, ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before initialization");
  }

  SECTION("RestartInitializationRequiresContext") {
    const std::filesystem::path filePath = "restart.rst";

    apo_test::CheckApoCharmmError(
        [&]() { integrator.initializeFromRestartFile(filePath); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before initializing from a restart file");
  }

  SECTION("TemperatureAndSurfaceTensionRequireContext") {
    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getInstantaneousTemperature()); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before computing instantaneous temperature");

    apo_test::CheckApoCharmmError(
        [&]() {
          static_cast<void>(integrator.getInstantaneousSurfaceTension());
        },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before computing instantaneous surface "
        "tension");
  }

  SECTION("PressureGettersRequireAComputedPressure") {
    const std::string noPressure =
        "No pressure has been computed since the integrator was last "
        "initialized; set a pressure frequency or attach a subscriber that "
        "needs pressure";
    const std::string noAverage =
        "No pressure has been averaged since the averages were last reset";

    apo_test::CheckApoCharmmError(
        [&]() {
          static_cast<void>(integrator.getInstantaneousPressureTensor());
        },
        ApoCharmmErrorCode::NotInitialized, noPressure);

    apo_test::CheckApoCharmmError(
        [&]() {
          static_cast<void>(integrator.getInstantaneousPressureScalar());
        },
        ApoCharmmErrorCode::NotInitialized, noPressure);

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getInternalVirial()); },
        ApoCharmmErrorCode::NotInitialized, noPressure);

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getAveragePressureTensor()); },
        ApoCharmmErrorCode::NotInitialized, noAverage);

    apo_test::CheckApoCharmmError(
        [&]() { static_cast<void>(integrator.getAveragePressureScalar()); },
        ApoCharmmErrorCode::NotInitialized, noAverage);
  }

  SECTION("DefaultRestartAndStepHooksAreNotImplemented") {
    const std::filesystem::path filePath = "restart.rst";

    CudaIntegratorPartialProbe probe(TIME_STEP);
    probe.setRemoveCenterOfMassFrequency(1000);
    probe.setCharmmContext(MakeInitializedContext());

    apo_test::CheckApoCharmmError(
        [&]() { probe.initializeFromRestartFile(filePath); },
        ApoCharmmErrorCode::NotImplemented,
        "CudaIntegrator::initializeFromRestartFile is not implemented by the "
        "base class");

    apo_test::CheckApoCharmmError(
        [&]() { probe.propagate(1); }, ApoCharmmErrorCode::NotImplemented,
        "CudaIntegrator::propagateOneStep is not implemented by the base "
        "class");
  }
}

TEST_CASE("CudaIntegratorBaseContextValidation") {
  SECTION("RejectsNullCharmmContext") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(nullptr); },
        ApoCharmmErrorCode::InvalidArgument, "CharmmContext must not be null");

    CHECK(integrator.getCharmmContext() == nullptr);
  }

  SECTION("RejectsUninitializedAtomCountWithoutPoisoningIntegrator") {
    CudaIntegratorProbe integrator(TIME_STEP);
    auto incompleteContext = std::make_shared<CharmmContext>();

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(incompleteContext); },
        ApoCharmmErrorCode::NotInitialized,
        "CharmmContext atom count is not initialized; observed -1");

    CHECK(integrator.getCharmmContext() == nullptr);

    auto initializedContext = MakeInitializedContext();
    CHECK_NOTHROW(integrator.setCharmmContext(initializedContext));
    CHECK(integrator.getCharmmContext() == initializedContext);
  }

  SECTION("InitializationFailureRollsBackAttachment") {
    CudaIntegrator integrator(TIME_STEP);
    auto context = MakeInitializedContext();

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(context); },
        ApoCharmmErrorCode::NotImplemented,
        "CudaIntegrator::initialize is not implemented by the base class");

    CHECK(integrator.getCharmmContext() == nullptr);
  }

  SECTION("RejectsSecondCharmmContext") {
    CudaIntegratorProbe integrator(TIME_STEP);
    auto context = MakeInitializedContext();
    integrator.setCharmmContext(context);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.setCharmmContext(context); },
        ApoCharmmErrorCode::InvalidArgument,
        "A CharmmContext object was already set for this CudaIntegrator.");

    CHECK(integrator.getCharmmContext() == context);
  }
}

TEST_CASE("CudaIntegratorBasePropagationValidation") {
  SECTION("RejectsZeroSteps") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(0); }, ApoCharmmErrorCode::InvalidArgument,
        "Number of propagation steps must be positive; observed 0");
    CHECK(integrator.getNumSteps() == 0);
    CHECK(integrator.getTotNumSteps() == 0ULL);
  }

  SECTION("RejectsNegativeSteps") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(-1); },
        ApoCharmmErrorCode::InvalidArgument,
        "Number of propagation steps must be positive; observed -1");
    CHECK(integrator.getNumSteps() == 0);
    CHECK(integrator.getTotNumSteps() == 0ULL);
  }

  SECTION("RequiresCharmmContext") {
    CudaIntegratorProbe integrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must be set before propagation");
  }

  SECTION("RequiresForceManager") {
    auto sourceContext = MakeInitializedContext();
    auto contextWithoutForceManager =
        std::make_shared<CharmmContext>(*sourceContext);
    REQUIRE(contextWithoutForceManager->getForceManager() == nullptr);

    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(contextWithoutForceManager);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "CharmmContext must have a ForceManager before propagation");
  }

  SECTION("RequiresInitializedForceManager") {
    auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                  "toppar_water_ions.str");
    auto psf =
        std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
    auto context = std::make_shared<CharmmContext>(psf, prm);
    context->useHolonomicConstraints(false);
    REQUIRE(context->getForceManager() != nullptr);
    REQUIRE(context->getForceManager()->isInitialized() == false);

    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "ForceManager must be initialized before propagation");
  }

  SECTION("RequiresCenterOfMassInterval") {
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(MakeInitializedContext());
    integrator.setRemoveCenterOfMassFrequency(0);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
        "removal frequency; set one with setRemoveCenterOfMassFrequency()");
    CHECK(integrator.getPropagateOneStepCount() == 0);
  }

  SECTION("HeuristicRequiresBuffer") {
    auto context = MakeInitializedContext();
    context->setCutoff(12.5f);
    context->setCtofnb(12.0f);
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::NotInitialized,
        "The nonbonded-list heuristic needs a buffer of at least 1 angstrom "
        "between the cutoff and ctofnb; observed 0.500000 angstroms. Set a "
        "positive nonbonded-list update frequency or a larger cutoff");

    // A fixed interval does not need the buffer.
    integrator.setNonbondedListUpdateFrequency(20);
    CHECK_NOTHROW(integrator.propagate(1));
  }

  SECTION("RemovedMotionsSetTheDegreesOfFreedom") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    // Under P1 without fixed atoms or restraints, the net translation along
    // x, y, and z is removed.
    CHECK(integrator.getNumDegreesOfFreedom() ==
          context->getNumDegreesOfFreedom() - 3);
  }

  SECTION("PositiveStepCountPropagates") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    CHECK(integrator.getInitializeCount() == 1);
    CHECK(integrator.getPropagateOneStepCount() == 0);

    CHECK_NOTHROW(integrator.propagate(3));

    CHECK(integrator.getNumSteps() == 3);
    CHECK(integrator.getTotNumSteps() == 3ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 3);
    CHECK(integrator.getPropagateOneStepCount() == 3);
    CHECK((integrator.completedBeforeStep ==
           std::vector<unsigned long long int>{0ULL, 1ULL, 2ULL}));

    CHECK_NOTHROW(integrator.propagate(2));
    CHECK(integrator.getTotNumSteps() == 5ULL);
    CHECK(integrator.getNumSteps() == 2);
  }

  SECTION("FailurePreservesOnlyCompletedSteps") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);
    integrator.failOnAttempt = 3;

    apo_test::CheckApoCharmmError([&]() { integrator.propagate(5); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate propagation failure");
    CHECK(integrator.getTotNumSteps() == 2ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 2);
    CHECK(integrator.getNumSteps() == 5);

    integrator.failOnAttempt = 0;
    CHECK_NOTHROW(integrator.propagate(1));
    CHECK(integrator.getTotNumSteps() == 3ULL);
    CHECK(integrator.getNumSteps() == 1);
  }

  SECTION("WallTimesCountCompletedCalls") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);

    integrator.propagate(3);
    const double firstWallTime = integrator.getPropagationWallTime();
    CHECK(firstWallTime > 0.0);
    CHECK(integrator.getTotalPropagationWallTime() == firstWallTime);

    integrator.propagate(2);
    const double secondWallTime = integrator.getPropagationWallTime();
    CHECK(secondWallTime > 0.0);
    CHECK(integrator.getTotalPropagationWallTime() ==
          Approx(firstWallTime + secondWallTime));

    // A call that fails partway counts nothing.
    integrator.failOnAttempt = integrator.getPropagateOneStepCount() + 2;
    apo_test::CheckApoCharmmError([&]() { integrator.propagate(3); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate propagation failure");
    CHECK(integrator.getPropagationWallTime() == secondWallTime);
    CHECK(integrator.getTotalPropagationWallTime() ==
          Approx(firstWallTime + secondWallTime));
  }

  SECTION("WrappedGetterDerivesFromFullCount") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);
    const auto maximum =
        static_cast<unsigned long long int>(std::numeric_limits<int>::max());
    integrator.setCompletedStepForTest(maximum - 1ULL);
    CHECK(integrator.getCurrentPropagatedStep() ==
          std::numeric_limits<int>::max() - 1);

    integrator.propagate(1);
    CHECK(integrator.getTotNumSteps() == maximum);
    CHECK(integrator.getCurrentPropagatedStep() ==
          std::numeric_limits<int>::max());
    integrator.propagate(1);
    CHECK(integrator.getTotNumSteps() == maximum + 1ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 0);
    integrator.propagate(1);
    CHECK(integrator.getTotNumSteps() == maximum + 2ULL);
    CHECK(integrator.getCurrentPropagatedStep() == 1);
  }

  SECTION("RejectsCompletedCounterOverflowBeforeSteps") {
    auto context = MakeInitializedContext();
    CudaIntegratorProbe integrator(TIME_STEP);
    integrator.setCharmmContext(context);
    const auto maximum = std::numeric_limits<unsigned long long int>::max();
    integrator.setCompletedStepForTest(maximum);
    apo_test::CheckApoCharmmError(
        [&]() { integrator.propagate(1); }, ApoCharmmErrorCode::InvalidArgument,
        "Requested propagation exceeds the completed-step counter range");
    CHECK(integrator.getTotNumSteps() == maximum);
    CHECK(integrator.getPropagateOneStepCount() == 0);
    CHECK(integrator.getNumSteps() == 0);
  }

  SECTION("SubscribersObserveRunAnnouncementsAndCompletedSteps") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(2);
    integrator->subscribe(subscriber);

    integrator->propagate(5);
    CHECK(
        (subscriber->startSteps == std::vector<unsigned long long int>{0ULL}));
    CHECK((subscriber->requestedLengths == std::vector<int>{5}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{2ULL, 4ULL}));
    CHECK((subscriber->endSteps == std::vector<unsigned long long int>{5ULL}));

    // CHARMM counts ISTEP from the start of the run, not from each call: the
    // frequency-2 subscriber reports at step 6 although this call has one step.
    integrator->propagate(1);
    CHECK((subscriber->startSteps ==
           std::vector<unsigned long long int>{0ULL, 5ULL}));
    CHECK((subscriber->requestedLengths == std::vector<int>{5, 1}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{2ULL, 4ULL, 6ULL}));
    CHECK((subscriber->endSteps ==
           std::vector<unsigned long long int>{5ULL, 6ULL}));
    CHECK(integrator->getTotNumSteps() == 6ULL);
    CHECK(subscriber->getStartStep().value() == 0ULL);

    // A subscriber added later begins its own run at the step count it first
    // observes, as a restarted CHARMM run would.
    auto lateSubscriber = std::make_shared<CountingSubscriber>(4);
    integrator->subscribe(lateSubscriber);
    CHECK_FALSE(lateSubscriber->getStartStep().has_value());
    integrator->propagate(3);
    CHECK(lateSubscriber->getStartStep().value() == 6ULL);
    CHECK(lateSubscriber->completedSteps.empty());
    integrator->propagate(1);
    CHECK((lateSubscriber->completedSteps ==
           std::vector<unsigned long long int>{10ULL}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{2ULL, 4ULL, 6ULL, 8ULL, 10ULL}));
  }

  SECTION("FrequencyChangeTakesEffectBetweenCalls") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(4);
    integrator->subscribe(subscriber);

    integrator->propagate(4);
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{4ULL}));

    // The schedule reads the frequency whenever it checks, and it still
    // counts from the start of the subscriber's run: every third step from
    // step 0.
    subscriber->setReportFrequency(3);
    integrator->propagate(5);
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{4ULL, 6ULL, 9ULL}));
    CHECK(subscriber->getStartStep().value() == 0ULL);
  }

  SECTION("SubscriberStartFailureDoesNotAdvanceClock") {
    auto context = MakeInitializedContext();
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(1);
    integrator->subscribe(subscriber);
    subscriber->failOnStart = true;
    apo_test::CheckApoCharmmError([&]() { integrator->propagate(3); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate subscriber start failure");
    CHECK(integrator->getTotNumSteps() == 0ULL);
    CHECK(integrator->getNumSteps() == 3);
    CHECK(integrator->getPropagateOneStepCount() == 0);
  }

  SECTION("SubscriberUpdateFailureKeepsCompletedStep") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(1);
    integrator->subscribe(subscriber);
    subscriber->failOnUpdate = true;
    apo_test::CheckApoCharmmError([&]() { integrator->propagate(3); },
                                  ApoCharmmErrorCode::Runtime,
                                  "Deliberate subscriber update failure");
    CHECK(integrator->getTotNumSteps() == 1ULL);
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{1ULL}));

    // A failed propagation does not reach the end-of-run hook.
    CHECK(subscriber->endSteps.empty());
  }

  SECTION("RestartImportStartsANewRunForAttachedSubscribers") {
    auto context = MakeInitializedContext();
    context->getPotentialEnergy().setToValue(0.0);
    auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
    integrator->setCharmmContext(context);
    auto subscriber = std::make_shared<CountingSubscriber>(4);
    integrator->subscribe(subscriber);
    integrator->propagate(3);
    CHECK(subscriber->getStartStep().value() == 0ULL);
    CHECK(subscriber->completedSteps.empty());

    // Resuming at NPRIV=1005 begins a new CHARMM-style run: the next report is
    // due at step 1009, not at the lifetime multiple 1008.
    integrator->restartCompletedSteps = 1005ULL;
    integrator->initializeFromRestartFile("unused.rst");
    CHECK_FALSE(subscriber->getStartStep().has_value());
    integrator->propagate(4);
    CHECK(subscriber->getStartStep().value() == 1005ULL);
    CHECK((subscriber->startSteps ==
           std::vector<unsigned long long int>{0ULL, 1005ULL}));
    CHECK((subscriber->completedSteps ==
           std::vector<unsigned long long int>{1009ULL}));
  }
}

TEST_CASE("CudaIntegratorBaseOnDemandEnergiesAndPressure") {
  auto context = MakeInitializedContext();
  context->getPotentialEnergy().setToValue(0.0);
  auto integrator = std::make_shared<CudaIntegratorProbe>(TIME_STEP);
  integrator->setCharmmContext(context);

  SECTION("WithoutSubscribersNothingIsDue") {
    integrator->propagate(3);

    CHECK((integrator->energiesDue == std::vector<bool>{false, false, false}));
    CHECK((integrator->pressureDue == std::vector<bool>{false, false, false}));
    CHECK(integrator->getRunStartPressureCount() == 0);
    CHECK(integrator->getRunStartEnergyCount() == 0);
  }

  SECTION("SubscriberNeedsFollowTheirSchedules") {
    auto energySubscriber = std::make_shared<CountingSubscriber>(3);
    energySubscriber->needsEnergiesFlag = true;
    auto pressureSubscriber = std::make_shared<CountingSubscriber>(3);
    pressureSubscriber->needsPressureFlag = true;
    integrator->subscribe(energySubscriber);
    integrator->subscribe(pressureSubscriber);

    integrator->propagate(6);

    // The step before a report also computes the energies, which the
    // high-frequency correction of the report uses.
    CHECK((integrator->energiesDue ==
           std::vector<bool>{false, true, true, false, true, true}));
    CHECK((integrator->pressureDue ==
           std::vector<bool>{false, false, true, false, false, true}));
    CHECK(integrator->getRunStartPressureCount() == 1);
    CHECK(integrator->getRunStartEnergyCount() == 1);

    // A continuing run does not report its starting state again.
    integrator->propagate(1);
    CHECK(integrator->getRunStartPressureCount() == 1);
    CHECK(integrator->getRunStartEnergyCount() == 1);
  }

  SECTION("EnergyChangeToleranceComputesEveryStep") {
    integrator->setEnergyChangeTolerance(20.0);

    integrator->propagate(3);

    CHECK((integrator->energiesDue == std::vector<bool>{true, true, true}));
    CHECK((integrator->pressureDue == std::vector<bool>{false, false, false}));
  }

  SECTION("PressureFrequencySelectsSteps") {
    integrator->setPressureFrequency(3);

    integrator->propagate(5);

    // The completed-step count after a step selects it.
    CHECK((integrator->pressureDue ==
           std::vector<bool>{false, false, true, false, false}));
    CHECK((integrator->energiesDue ==
           std::vector<bool>{false, false, false, false, false}));
    CHECK(integrator->getRunStartPressureCount() == 0);
  }

  SECTION("RestartImportRequestsANewRunStartPressure") {
    auto pressureSubscriber = std::make_shared<CountingSubscriber>(4);
    pressureSubscriber->needsPressureFlag = true;
    integrator->subscribe(pressureSubscriber);

    integrator->propagate(2);
    CHECK(integrator->getRunStartPressureCount() == 1);

    integrator->restartCompletedSteps = 10ULL;
    integrator->initializeFromRestartFile("unused.rst");
    integrator->propagate(1);
    CHECK(integrator->getRunStartPressureCount() == 2);
  }
}

TEST_CASE("CudaIntegratorBaseSubscriberManagement") {
  auto integrator = std::make_shared<CudaIntegrator>(TIME_STEP);

  auto sub2 = std::make_shared<CountingSubscriber>(2);
  auto sub3 = std::make_shared<CountingSubscriber>(3);

  SECTION("SubscribeNullSubscriberThrows") {
    apo_test::CheckApoCharmmError([&]() { integrator->subscribe(nullptr); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Subscriber must not be null");

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("SubscribeRequiresSharedOwnership") {
    CudaIntegrator stackIntegrator(TIME_STEP);

    apo_test::CheckApoCharmmError(
        [&]() { stackIntegrator.subscribe(sub2); },
        ApoCharmmErrorCode::NotInitialized,
        "CudaIntegrator must be owned by std::shared_ptr before subscribing");

    CHECK(stackIntegrator.getSubscribers().empty() == true);
  }

  SECTION("SubscribeSingleSubscriber") {
    integrator->subscribe(sub2);

    REQUIRE(integrator->getSubscribers().size() == 1);

    CHECK(integrator->getSubscribers()[0] == sub2);
  }

  SECTION("SubscribeDuplicateSubscriberThrowsWithoutAddingIt") {
    integrator->subscribe(sub2);

    apo_test::CheckApoCharmmError(
        [&]() { integrator->subscribe(sub2); },
        ApoCharmmErrorCode::InvalidArgument,
        "Subscriber is already subscribed to this CudaIntegrator");

    REQUIRE(integrator->getSubscribers().size() == 1);
    CHECK(integrator->getSubscribers()[0] == sub2);
  }

  SECTION("SubscribeSubscriberList") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    REQUIRE(integrator->getSubscribers().size() == 2);

    CHECK(integrator->getSubscribers()[0] == sub2);
    CHECK(integrator->getSubscribers()[1] == sub3);
  }

  SECTION("UnsubscribeSingleSubscriber") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    integrator->unsubscribe(sub2);

    REQUIRE(integrator->getSubscribers().size() == 1);

    CHECK(integrator->getSubscribers()[0] == sub3);
  }

  SECTION("UnsubscribeSubscriberList") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    integrator->unsubscribe(
        std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("UnsubscribeTheIntegratorsOwnList") {
    integrator->subscribe(std::vector<std::shared_ptr<Subscriber>>{sub2, sub3});

    // Each removal shrinks the vector that getSubscribers() returns.
    integrator->unsubscribe(integrator->getSubscribers());

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("UnsubscribeNullSubscriberThrows") {
    apo_test::CheckApoCharmmError([&]() { integrator->unsubscribe(nullptr); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Subscriber must not be null");

    CHECK(integrator->getSubscribers().empty() == true);
  }

  SECTION("UnsubscribeMissingSubscriberThrows") {
    apo_test::CheckApoCharmmError([&]() { integrator->unsubscribe(sub2); },
                                  ApoCharmmErrorCode::InvalidArgument,
                                  "Subscriber not found (file \"\")");
  }
}
