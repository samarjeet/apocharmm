// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II, Samarjeet Prasad
//
// ENDLICENSE

#include "CudaIntegrator.h"

#include "ApoCharmmError.h"
#include "Constants.h"
#include "Subscriber.h"
#include "TimerProfile.h"
#include "cuda_utils.h"
#include "gpu_utils.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>

CudaIntegrator::CudaIntegrator(void)
    : m_TimeStep(0.0), m_Context(nullptr), m_HolonomicConstraint(nullptr),
      m_UsingHolonomicConstraints(false), m_FixedAtomsRevision(0),
      m_CoordinatesVelocitiesRevision(0), m_CoordsRef(), m_Stream(nullptr),
      m_StepsSinceNeighborListUpdate(1), m_TotNumSteps(0), m_NumSteps(0),
      m_PropagationWallTime(0.0), m_TotalPropagationWallTime(0.0),
      m_TimerProfileIndex(-1), m_Subscribers(),
      m_NonbondedListUpdateFrequency(-1), m_ImageUpdateFrequency(50),
      m_RemoveCenterOfMassFrequency(0), m_PressureFrequency(0),
      m_EnergyChangeTolerance(0.0), m_ReferenceTemperature(298.15),
      m_UsingLegacyTemperature(false), m_NumDegreesOfFreedom(0),
      m_RemovedMotions(), m_AverageTemperatureWindowSize(0),
      m_KineticEnergyEstimators(), m_KineticEnergyPartialSums(),
      m_AverageTemperatureEstimators(), m_HighFrequencyTerms(),
      m_HasKineticEnergyHistory(false), m_HasPotentialEnergyOld(false),
      m_TotalEnergyOld(0.0), m_HasTotalEnergyOld(false),
      m_CenterOfMassPartialSums(), m_CenterOfMass(), m_NeighborListCoords(),
      m_NeighborListUpdateFlag(), m_PressureCalculator() {
  m_Stream = std::make_shared<cudaStream_t>();
  cudaCheck(cudaStreamCreate(m_Stream.get()));

  try {
    m_KineticEnergyEstimators.resize(4);
    m_AverageTemperatureEstimators.resize(2);
    m_HighFrequencyTerms.resize(7);
    m_CenterOfMass.resize(4);
    m_NeighborListUpdateFlag.resize(1);
    m_KineticEnergyEstimators.setToValue(0.0);
    m_AverageTemperatureEstimators.setToValue(0.0);
    this->resetHighFrequencyTerms();

    m_PressureCalculator.setStream(m_Stream);
  } catch (...) {
    destroy_cuda_stream_noexcept(m_Stream.get());
    m_Stream.reset();

    throw;
  }
}

CudaIntegrator::CudaIntegrator(const double timeStep) : CudaIntegrator() {
  this->setTimeStep(timeStep);
}

CudaIntegrator::~CudaIntegrator(void) noexcept {
  if (m_Stream != nullptr) {
    destroy_cuda_stream_noexcept(m_Stream.get());
    m_Stream.reset();
  }
}

void CudaIntegrator::setTimeStep(const double timeStep) {
  APOCHARMM_REQUIRE(
      std::isfinite(timeStep), ApoCharmmErrorCode::InvalidArgument,
      "Time step must be finite; observed " + std::to_string(timeStep));

  APOCHARMM_REQUIRE(timeStep > 0.0, ApoCharmmErrorCode::InvalidArgument,
                    "Time step must be positive; observed " +
                        std::to_string(timeStep));

  // The internal time step is in AKMA time.
  m_TimeStep = timeStep / charmm::constants::timfac;

  return;
}

void CudaIntegrator::setCharmmContext(std::shared_ptr<CharmmContext> context) {
  const TimerProfile::Scope scope(TimerProfile::Row::IntegratorSetup);

  APOCHARMM_REQUIRE(context != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "CharmmContext must not be null");

  APOCHARMM_REQUIRE(
      m_Context == nullptr, ApoCharmmErrorCode::InvalidArgument,
      "A CharmmContext object was already set for this CudaIntegrator.");

  const int numAtoms = context->getNumAtoms();
  APOCHARMM_REQUIRE(numAtoms >= 0, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext atom count is not initialized; observed " +
                        std::to_string(numAtoms));

  m_Context = context;

  try {
    this->resizeAtomArrays(numAtoms);

    m_UsingHolonomicConstraints = m_Context->usingHolonomicConstraints();
    if (m_UsingHolonomicConstraints) {
      m_HolonomicConstraint = std::make_shared<CudaHolonomicConstraint>();
      m_HolonomicConstraint->setCharmmContext(context);
      m_HolonomicConstraint->setup(m_TimeStep);
      m_HolonomicConstraint->setStream(m_Stream);
    }

    m_FixedAtomsRevision = context->getFixedAtomsRevision();
    this->synchronizeFixedAtoms();
    this->updateDegreesOfFreedom();
    this->resetHighFrequencyTerms();
    m_PressureCalculator.clearPressure();
    this->initializeImpl();
    m_CoordinatesVelocitiesRevision =
        context->getCoordinatesVelocitiesRevision();
  } catch (...) {
    m_HolonomicConstraint.reset();
    m_UsingHolonomicConstraints = false;
    m_Context.reset();
    throw;
  }

  return;
}

void CudaIntegrator::setNonbondedListUpdateFrequency(const int freq) {
  APOCHARMM_REQUIRE(
      freq != 0, ApoCharmmErrorCode::InvalidArgument,
      "Nonbonded-list update frequency must be nonzero; observed " +
          std::to_string(freq));

  m_NonbondedListUpdateFrequency = freq;

  return;
}

void CudaIntegrator::setImageUpdateFrequency(const int freq) {
  APOCHARMM_REQUIRE(freq != 0, ApoCharmmErrorCode::InvalidArgument,
                    "Image update frequency must be nonzero; observed " +
                        std::to_string(freq));

  m_ImageUpdateFrequency = freq;

  return;
}

void CudaIntegrator::setRemoveCenterOfMassFrequency(const int freq) {
  APOCHARMM_REQUIRE(
      freq >= 0, ApoCharmmErrorCode::InvalidArgument,
      "Center-of-mass removal frequency must be non-negative; observed " +
          std::to_string(freq));

  m_RemoveCenterOfMassFrequency = freq;

  return;
}

void CudaIntegrator::setPressureFrequency(const int freq) {
  APOCHARMM_REQUIRE(freq >= 0, ApoCharmmErrorCode::InvalidArgument,
                    "Pressure frequency must be non-negative; observed " +
                        std::to_string(freq));

  m_PressureFrequency = freq;

  return;
}

void CudaIntegrator::setEnergyChangeTolerance(const double tolerance) {
  APOCHARMM_REQUIRE(std::isfinite(tolerance),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Energy-change tolerance must be finite; observed " +
                        std::to_string(tolerance));

  APOCHARMM_REQUIRE(tolerance >= 0.0, ApoCharmmErrorCode::InvalidArgument,
                    "Energy-change tolerance must be non-negative; observed " +
                        std::to_string(tolerance));

  m_EnergyChangeTolerance = tolerance;

  return;
}

void CudaIntegrator::setReferenceTemperature(
    const double referenceTemperature) {
  this->requireCurrentState();

  APOCHARMM_REQUIRE(std::isfinite(referenceTemperature),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Reference temperature must be finite; observed " +
                        std::to_string(referenceTemperature));

  APOCHARMM_REQUIRE(referenceTemperature >= 0.0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Reference temperature must be non-negative; observed " +
                        std::to_string(referenceTemperature));

  m_ReferenceTemperature = referenceTemperature;

  return;
}

void CudaIntegrator::useLegacyTemperature(const bool usingLegacyTemperature) {
  this->requireCurrentState();
  m_UsingLegacyTemperature = usingLegacyTemperature;
  return;
}

void CudaIntegrator::resetAverages(void) {
  this->requireCurrentState();
  m_AverageTemperatureWindowSize = 0;
  m_AverageTemperatureEstimators.setToValue(0.0);
  m_PressureCalculator.resetAverages();
  return;
}

const char *CudaIntegrator::getIntegratorName(void) const {
  return "CudaIntegrator";
}

double CudaIntegrator::getTimeStep(void) const {
  return (m_TimeStep * charmm::constants::timfac);
}

std::shared_ptr<CharmmContext> CudaIntegrator::getCharmmContext(void) const {
  return m_Context;
}

int CudaIntegrator::getNonbondedListUpdateFrequency(void) const {
  return m_NonbondedListUpdateFrequency;
}

int CudaIntegrator::getImageUpdateFrequency(void) const {
  return m_ImageUpdateFrequency;
}

int CudaIntegrator::getRemoveCenterOfMassFrequency(void) const {
  return m_RemoveCenterOfMassFrequency;
}

int CudaIntegrator::getPressureFrequency(void) const {
  return m_PressureFrequency;
}

double CudaIntegrator::getEnergyChangeTolerance(void) const {
  return m_EnergyChangeTolerance;
}

double CudaIntegrator::getReferenceTemperature(void) const {
  this->requireCurrentState();
  return m_ReferenceTemperature;
}

bool CudaIntegrator::usingLegacyTemperature(void) const {
  this->requireCurrentState();
  return m_UsingLegacyTemperature;
}

const std::vector<std::shared_ptr<Subscriber>> &
CudaIntegrator::getSubscribers(void) const {
  return m_Subscribers;
}

int CudaIntegrator::getCurrentPropagatedStep(void) const {
  return CudaIntegrator::wrapCurrentPropagatedStep(m_TotNumSteps);
}

unsigned long long int CudaIntegrator::getTotNumSteps(void) const {
  return m_TotNumSteps;
}

int CudaIntegrator::getNumSteps(void) const { return m_NumSteps; }

double CudaIntegrator::getPropagationWallTime(void) const {
  return m_PropagationWallTime;
}

double CudaIntegrator::getTotalPropagationWallTime(void) const {
  return m_TotalPropagationWallTime;
}

int CudaIntegrator::getNumDegreesOfFreedom(void) const {
  return m_NumDegreesOfFreedom;
}

int CudaIntegrator::getAverageTemperatureWindowSize(void) const {
  return m_AverageTemperatureWindowSize;
}

int CudaIntegrator::getAveragePressureWindowSize(void) const {
  return m_PressureCalculator.getAverageWindowSize();
}

const CudaContainer<double> &
CudaIntegrator::getKineticEnergyEstimators(void) const {
  this->requireCurrentState();
  m_KineticEnergyEstimators.transferToHost(*m_Stream);
  return m_KineticEnergyEstimators;
}

const CudaContainer<double> &
CudaIntegrator::getAverageTemperatureEstimators(void) const {
  this->requireCurrentState();
  m_AverageTemperatureEstimators.transferToHost(*m_Stream);
  return m_AverageTemperatureEstimators;
}

double CudaIntegrator::getHighFrequencyCorrectedKineticEnergy(void) const {
  this->requireCurrentState();
  m_HighFrequencyTerms.transferToHost(*m_Stream);
  return m_HighFrequencyTerms[0];
}

double CudaIntegrator::getHighFrequencyCorrection(void) const {
  this->requireCurrentState();
  m_HighFrequencyTerms.transferToHost(*m_Stream);
  return m_HighFrequencyTerms[1];
}

double CudaIntegrator::getHighFrequencyCorrectedTotalEnergy(void) const {
  this->requireCurrentState();
  m_HighFrequencyTerms.transferToHost(*m_Stream);
  return m_HighFrequencyTerms[2];
}

const CudaContainer<double> &CudaIntegrator::getInternalVirial(void) const {
  this->requireCurrentState();
  this->requirePressure();
  const CudaContainer<double> &internalVirial =
      m_PressureCalculator.getInternalVirial();
  internalVirial.transferToHost(*m_Stream);
  return internalVirial;
}

const CudaContainer<double> &
CudaIntegrator::getInstantaneousPressureTensor(void) const {
  this->requireCurrentState();
  this->requirePressure();
  const CudaContainer<double> &pressureTensor =
      m_PressureCalculator.getPressureTensor();
  pressureTensor.transferToHost(*m_Stream);
  return pressureTensor;
}

const CudaContainer<double> &
CudaIntegrator::getInstantaneousPressureScalar(void) const {
  this->requireCurrentState();
  this->requirePressure();
  const CudaContainer<double> &pressureScalar =
      m_PressureCalculator.getPressureScalar();
  pressureScalar.transferToHost(*m_Stream);
  return pressureScalar;
}

const CudaContainer<double> &
CudaIntegrator::getAveragePressureTensor(void) const {
  this->requireCurrentState();
  this->requireAveragePressure();
  const CudaContainer<double> &averagePressureTensor =
      m_PressureCalculator.getAveragePressureTensor();
  averagePressureTensor.transferToHost(*m_Stream);
  return averagePressureTensor;
}

const CudaContainer<double> &
CudaIntegrator::getAveragePressureScalar(void) const {
  this->requireCurrentState();
  this->requireAveragePressure();
  const CudaContainer<double> &averagePressureScalar =
      m_PressureCalculator.getAveragePressureScalar();
  averagePressureScalar.transferToHost(*m_Stream);
  return averagePressureScalar;
}

double CudaIntegrator::getAverageTemperature(void) const {
  const CudaContainer<double> &averageTemperature =
      this->getAverageTemperatureEstimators();
  return averageTemperature[m_UsingLegacyTemperature ? 1 : 0];
}

double CudaIntegrator::getInstantaneousTemperature(void) const {
  APOCHARMM_REQUIRE(
      m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must be set before computing instantaneous temperature");

  const CudaContainer<double> &kineticEnergy =
      this->getKineticEnergyEstimators();
  const double ndegf = static_cast<double>(m_NumDegreesOfFreedom);
  return (kineticEnergy[m_UsingLegacyTemperature ? 1 : 0] /
          (0.5 * ndegf * charmm::constants::kBoltz));
}

double CudaIntegrator::getInstantaneousSurfaceTension(void) const {
  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext must be set before computing instantaneous "
                    "surface tension");

  const CudaContainer<double> &pressureTensor =
      this->getInstantaneousPressureTensor();

  return (0.5 * m_Context->getBoxDimensions()[2] *
          (pressureTensor[8] - 0.5 * (pressureTensor[0] + pressureTensor[4])) /
          charmm::constants::surfaceTensionFactor);
}

void CudaIntegrator::initialize(void) {
  const TimerProfile::Scope scope(TimerProfile::Row::IntegratorSetup);

  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext must be set before initialization");

  this->resizeAtomArrays(m_Context->getNumAtoms());
  this->synchronizeFixedAtoms();
  this->updateDegreesOfFreedom();
  this->resetHighFrequencyTerms();
  m_PressureCalculator.clearPressure();
  this->initializeImpl();
  m_CoordinatesVelocitiesRevision =
      m_Context->getCoordinatesVelocitiesRevision();

  return;
}

void CudaIntegrator::initializeFromRestartFile(
    const std::filesystem::path &rstFilePath) {
  const TimerProfile::Scope scope(TimerProfile::Row::IntegratorSetup);

  APOCHARMM_REQUIRE(
      m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must be set before initializing from a restart file");

  this->requireCurrentState();
  this->updateDegreesOfFreedom();
  this->initializeFromRestartFileImpl(rstFilePath);
  this->synchronizeFixedAtoms();

  // The loaded coordinates and velocities replace any set before.
  m_CoordinatesVelocitiesRevision =
      m_Context->getCoordinatesVelocitiesRevision();

  // The restored state replaces the one the latest pressure and the
  // high-frequency terms describe.
  m_PressureCalculator.clearPressure();
  this->resetHighFrequencyTerms();

  // Continuing from a restart begins a new run for every attached subscriber.
  // The next propagate() fixes the new origin at the imported step.
  for (const auto &subscriber : m_Subscribers)
    subscriber->setStartStep(std::nullopt);

  return;
}

void CudaIntegrator::propagate(const int numSteps) {
  APOCHARMM_REQUIRE(numSteps > 0, ApoCharmmErrorCode::InvalidArgument,
                    "Number of propagation steps must be positive; observed " +
                        std::to_string(numSteps));

  this->requirePropagationReady();

  // The particle-mesh Ewald forces do not sum exactly to zero, so the net
  // momentum drifts unless it is removed or Langevin friction damps it.
  APOCHARMM_REQUIRE(
      m_RemoveCenterOfMassFrequency > 0 || this->usesLangevinDynamics(),
      ApoCharmmErrorCode::NotInitialized,
      "Dynamics with particle-mesh Ewald needs a positive center-of-mass "
      "removal frequency; set one with setRemoveCenterOfMassFrequency()");

  if (m_NonbondedListUpdateFrequency < 0) {
    const double buffer = static_cast<double>(m_Context->getCutoff()) -
                          static_cast<double>(m_Context->getCtofnb());
    APOCHARMM_REQUIRE(buffer >= 1.0, ApoCharmmErrorCode::NotInitialized,
                      "The nonbonded-list heuristic needs a buffer of at least "
                      "1 angstrom between the cutoff and ctofnb; observed " +
                          std::to_string(buffer) +
                          " angstroms. Set a positive nonbonded-list update "
                          "frequency or a larger cutoff");
  }

  this->synchronizeFixedAtoms();
  this->updateDegreesOfFreedom();

  const unsigned long long int requestedSteps =
      static_cast<unsigned long long int>(numSteps);
  APOCHARMM_REQUIRE(
      requestedSteps <=
          std::numeric_limits<unsigned long long int>::max() - m_TotNumSteps,
      ApoCharmmErrorCode::InvalidArgument,
      "Requested propagation exceeds the completed-step counter range");

  // The clocks are read where the host already waits for the GPU: here, after
  // the previous work, around the subscriber callbacks, which follow the
  // synchronization at the end of the run start and of every step, and after
  // the last callback.
  Timer propagationTimer;
  Timer outputTimer;
  propagationTimer.start();

  this->resetNeighborList();
  m_StepsSinceNeighborListUpdate = 0;

  // When coordinates or velocities changed on the context since the integrator
  // last saw them, the trajectory starts again from them. The new velocities
  // lose the net motion that dynamics removes, and the high-frequency terms and
  // the temperature averages start again.
  if (m_Context->getCoordinatesVelocitiesRevision() !=
      m_CoordinatesVelocitiesRevision) {
    this->subtractCenterOfMassMotion(m_Context->getVelocitiesInverseMasses());
    this->resetHighFrequencyTerms();
    m_PressureCalculator.clearPressure();
    m_AverageTemperatureWindowSize = 0;
    m_AverageTemperatureEstimators.setToValue(0.0);
    this->computeStartUpState();
    m_CoordinatesVelocitiesRevision =
        m_Context->getCoordinatesVelocitiesRevision();
  }

  m_NumSteps = numSteps;
  const unsigned long long int startStep = m_TotNumSteps;

  // A subscriber that starts a run reports the state the run starts from, which
  // no step has computed.
  bool runStartEnergiesNeeded = false;
  bool runStartPressureNeeded = false;
  for (const auto &subscriber : m_Subscribers) {
    if (!subscriber->getStartStep().has_value()) {
      runStartEnergiesNeeded =
          runStartEnergiesNeeded || subscriber->needsEnergies();
      runStartPressureNeeded =
          runStartPressureNeeded || subscriber->needsPressure();
    }
  }

  // After a start-up or a restart load, no step has computed the energy of the
  // starting state, which the first steps of the run use as the energy of the
  // step before them. A subscriber that reports after one of those steps needs
  // it.
  if (!m_HasKineticEnergyHistory && this->areEnergiesDueAfterStep())
    runStartEnergiesNeeded = true;

  this->computeRunStartState(runStartEnergiesNeeded, runStartPressureNeeded);

  for (const auto &subscriber : m_Subscribers) {
    // Announce before fixing the origin so a subscriber can tell a fresh run
    // (empty origin) from a continuing one. The first propagation after
    // subscription (or after a subscriber reset) fixes that origin.
    outputTimer.start();
    subscriber->onPropagationStart(startStep, numSteps);
    outputTimer.stop();
    if (!subscriber->getStartStep().has_value())
      subscriber->setStartStep(startStep);
  }

  for (int i = 0; i < numSteps; i++) {
    this->propagateOneStepImpl();

    m_TotNumSteps++;
    m_StepsSinceNeighborListUpdate++;

    // Check if report is needed for one or more of the subscribers.
    this->reportIfNeeded(outputTimer);
  }

  for (const auto &subscriber : m_Subscribers) {
    outputTimer.start();
    subscriber->onPropagationEnd();
    outputTimer.stop();
  }

  propagationTimer.stop();
  m_PropagationWallTime = propagationTimer.getElapsedTime();
  m_TotalPropagationWallTime += m_PropagationWallTime;

  // Only a call that reaches this point counts in the timer profile.
  TimerProfile::addTime(TimerProfile::Row::Dynamics, m_PropagationWallTime);
  TimerProfile::addTime(TimerProfile::Row::Output,
                        outputTimer.getElapsedTime());
  TimerProfile::addPropagation(
      m_TimerProfileIndex, this->getIntegratorName(), numSteps,
      static_cast<double>(numSteps) * this->getTimeStep(),
      m_PropagationWallTime);

  return;
}

void CudaIntegrator::subscribe(std::shared_ptr<Subscriber> subscriber) {
  APOCHARMM_REQUIRE(subscriber != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "Subscriber must not be null");

  APOCHARMM_REQUIRE(std::find(m_Subscribers.begin(), m_Subscribers.end(),
                              subscriber) == m_Subscribers.end(),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Subscriber is already subscribed to this CudaIntegrator");

  const std::shared_ptr<CudaIntegrator> integrator =
      this->weak_from_this().lock();
  APOCHARMM_REQUIRE(
      integrator != nullptr, ApoCharmmErrorCode::NotInitialized,
      "CudaIntegrator must be owned by std::shared_ptr before subscribing");

  subscriber->setCharmmContext(m_Context);
  subscriber->setIntegrator(integrator);

  // A new subscription starts a new run whose origin is fixed by the next
  // propagate() call, so a restart loaded after subscribing is honored.
  subscriber->setStartStep(std::nullopt);
  m_Subscribers.push_back(subscriber);

  return;
}

void CudaIntegrator::subscribe(
    const std::vector<std::shared_ptr<Subscriber>> &subscribers) {
  for (std::shared_ptr<Subscriber> subscriber : subscribers)
    this->subscribe(subscriber);
  return;
}

void CudaIntegrator::unsubscribe(std::shared_ptr<Subscriber> subscriber) {
  APOCHARMM_REQUIRE(subscriber != nullptr, ApoCharmmErrorCode::InvalidArgument,
                    "Subscriber must not be null");

  const auto subIterator =
      std::find(m_Subscribers.begin(), m_Subscribers.end(), subscriber);

  APOCHARMM_REQUIRE(subIterator != m_Subscribers.end(),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Subscriber not found (file \"" +
                        subscriber->getFilePath().string() + "\")");

  m_Subscribers.erase(subIterator);

  return;
}

void CudaIntegrator::unsubscribe(
    const std::vector<std::shared_ptr<Subscriber>> &subscribers) {
  // The argument may be getSubscribers(), the vector that each removal erases
  // from, so the loop runs over a copy.
  const std::vector<std::shared_ptr<Subscriber>> subscribersToRemove =
      subscribers;
  for (std::shared_ptr<Subscriber> subscriber : subscribersToRemove)
    this->unsubscribe(subscriber);
  return;
}

void CudaIntegrator::initializeImpl(void) {
  APOCHARMM_THROW(
      ApoCharmmErrorCode::NotImplemented,
      "CudaIntegrator::initialize is not implemented by the base class");
}

void CudaIntegrator::initializeFromRestartFileImpl(
    const std::filesystem::path &rstFilePath) {
  static_cast<void>(rstFilePath);
  APOCHARMM_THROW(ApoCharmmErrorCode::NotImplemented,
                  "CudaIntegrator::initializeFromRestartFile is not "
                  "implemented by the base class");
}

void CudaIntegrator::propagateOneStepImpl(void) {
  APOCHARMM_THROW(
      ApoCharmmErrorCode::NotImplemented,
      "CudaIntegrator::propagateOneStep is not implemented by the base class");
}

void CudaIntegrator::requireCurrentState(void) const { return; }

void CudaIntegrator::resizeAtomArrays(const int numAtoms) {
  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  m_CoordsRef.resize(numAtoms);
  m_NeighborListCoords.resize(numAtoms);
  // A run start adds the work of the forces as a fifth component.
  m_KineticEnergyPartialSums.resize(5 * numBlocks);
  m_CenterOfMassPartialSums.resize(4 * numBlocks);
  m_PressureCalculator.setNumAtoms(numAtoms);

  return;
}

__global__ static void
ZeroFixedAtomVelocitiesKernel(double4 *__restrict__ velMass,
                              const int *__restrict__ fixedAtomFlags,
                              const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    if (fixedAtomFlags[i] != 0) {
      velMass[i].x = 0.0;
      velMass[i].y = 0.0;
      velMass[i].z = 0.0;
    }
  }

  return;
}

void CudaIntegrator::zeroFixedAtomMotion(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      ZeroFixedAtomVelocitiesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
          m_Context->getFixedAtomFlags().getDeviceArray().data(), numAtoms));
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

void CudaIntegrator::removeCenterOfMassMotion(void) {
  APOCHARMM_THROW(ApoCharmmErrorCode::NotImplemented,
                  "CudaIntegrator::removeCenterOfMassMotion is not implemented "
                  "by the base class");
}

void CudaIntegrator::resetNeighborList(void) {
  m_Context->resetNeighborList();

  // The nonbonded-list heuristic measures displacements from these coordinates.
  copy_DtoD_async<double4>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_NeighborListCoords.getDeviceArray().data(), m_Context->getNumAtoms(),
      *m_Stream);
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

void CudaIntegrator::computeStartUpState(void) {
  this->initializeImpl();
  return;
}

void CudaIntegrator::computeRunStartState(const bool energiesNeeded,
                                          const bool pressureNeeded) {
  static_cast<void>(energiesNeeded);
  static_cast<void>(pressureNeeded);
  return;
}

bool CudaIntegrator::isPressureDueAfterStep(void) const {
  // A frequency selects the steps whose completed-step count after them is a
  // multiple of it, which are the steps that reports show.
  if (m_PressureFrequency > 0 &&
      (m_TotNumSteps + 1ULL) %
              static_cast<unsigned long long int>(m_PressureFrequency) ==
          0ULL) {
    return true;
  }

  for (std::size_t i = 0; i < m_Subscribers.size(); i++) {
    if (this->isSubscriberDueAfterStep(i, 1) &&
        m_Subscribers[i]->needsPressure()) {
      return true;
    }
  }

  return false;
}

bool CudaIntegrator::usesLangevinDynamics(void) const { return false; }

void CudaIntegrator::requirePropagationReady(void) const {
  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext must be set before propagation");

  const std::shared_ptr<ForceManager> forceManager =
      m_Context->getForceManager();

  APOCHARMM_REQUIRE(
      forceManager != nullptr, ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must have a ForceManager before propagation");

  APOCHARMM_REQUIRE(forceManager->isInitialized(),
                    ApoCharmmErrorCode::NotInitialized,
                    "ForceManager must be initialized before propagation");

  this->requireCurrentState();

  return;
}

void CudaIntegrator::synchronizeFixedAtoms(void) {
  const std::uint64_t revision = m_Context->getFixedAtomsRevision();
  if (revision != m_FixedAtomsRevision) {
    if (m_UsingHolonomicConstraints)
      m_HolonomicConstraint->setup(m_TimeStep);
    m_FixedAtomsRevision = revision;
  }

  if (m_Context->getNumFixedAtoms() == 0)
    return;

  this->zeroFixedAtomMotion();

  return;
}

void CudaIntegrator::updateDegreesOfFreedom(void) {
  const std::shared_ptr<ForceManager> forceManager =
      m_Context->getForceManager();

  // Fixed atoms, restraints that hold atoms in place, and the random and
  // friction forces of Langevin dynamics all act on the net momentum, so no
  // global motion is conserved and none is removed. The P21 screw axis maps a
  // translation along y or z onto its opposite, so only the x translation is
  // conserved under P21.
  const bool removesNone =
      this->usesLangevinDynamics() || m_Context->getNumFixedAtoms() > 0 ||
      (forceManager != nullptr && forceManager->anchorsSystem());
  const bool removesYZ =
      !removesNone && m_Context->getPeriodicBoundaryCondition() != PBC::P21;
  m_RemovedMotions = {!removesNone, removesYZ, removesYZ};

  const int numRemovedMotions = static_cast<int>(
      std::count(m_RemovedMotions.begin(), m_RemovedMotions.end(), true));
  m_NumDegreesOfFreedom =
      std::max(1, m_Context->getNumDegreesOfFreedom() - numRemovedMotions);

  return;
}

void CudaIntegrator::updateNeighborListIfDue(void) {
  // propagate() updated the images and the list before the call's first step.
  if (m_StepsSinceNeighborListUpdate == 0)
    return;

  const int step = m_StepsSinceNeighborListUpdate;

  bool atomLeftBuffer = false;
  if (m_NonbondedListUpdateFrequency < 0 &&
      step % (-m_NonbondedListUpdateFrequency) == 0) {
    atomLeftBuffer = this->hasAtomLeftNeighborListBuffer();
  }

  const bool imagesDue = (m_ImageUpdateFrequency > 0)
                             ? (step % m_ImageUpdateFrequency == 0)
                             : atomLeftBuffer;
  const bool listDue = (m_NonbondedListUpdateFrequency > 0)
                           ? (step % m_NonbondedListUpdateFrequency == 0)
                           : atomLeftBuffer;

  if (imagesDue) {
    // Moving molecules into the primary cell also rebuilds the list.
    this->resetNeighborList();
  } else if (listDue) {
    m_Context->getForceManager()->resetNeighborList(
        m_Context->getCoordinatesChargesSP().getDeviceArray().data());
    copy_DtoD_async<double4>(
        m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
        m_NeighborListCoords.getDeviceArray().data(), m_Context->getNumAtoms(),
        *m_Stream);
  }

  return;
}

void CudaIntegrator::removeCenterOfMassMotionIfDue(
    const unsigned long long int completedSteps) {
  if (m_RemoveCenterOfMassFrequency == 0 ||
      completedSteps % static_cast<unsigned long long int>(
                           m_RemoveCenterOfMassFrequency) !=
          0ULL) {
    return;
  }

  this->removeCenterOfMassMotion();

  // The temperature averages start again after each center-of-mass step.
  m_AverageTemperatureWindowSize = 0;
  m_AverageTemperatureEstimators.setToValue(0.0);

  return;
}

template <int blockSize>
__global__ static void CenterOfMassMotionPartialSumsKernel(
    double *__restrict__ centerOfMassPartialSums,
    const double4 *__restrict__ values, const double4 *__restrict__ velMass,
    const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  double sums[4] = {0.0, 0.0, 0.0, 0.0};
  for (int i = index; i < numAtoms; i += stride) {
    const double mass = 1.0 / velMass[i].w;
    sums[0] += mass * values[i].x;
    sums[1] += mass * values[i].y;
    sums[2] += mass * values[i].z;
    sums[3] += mass;
  }

  StoreTensorPartialSums<blockSize, 4>(centerOfMassPartialSums, sums);

  return;
}

__global__ static void
SubtractCenterOfMassMotionKernel(double4 *__restrict__ values,
                                 const double *__restrict__ centerOfMass,
                                 const int numAtoms, const bool removesX,
                                 const bool removesY, const bool removesZ) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  const double invTotalMass = 1.0 / centerOfMass[3];
  const double meanX = removesX ? centerOfMass[0] * invTotalMass : 0.0;
  const double meanY = removesY ? centerOfMass[1] * invTotalMass : 0.0;
  const double meanZ = removesZ ? centerOfMass[2] * invTotalMass : 0.0;

  for (int i = index; i < numAtoms; i += stride) {
    values[i].x -= meanX;
    values[i].y -= meanY;
    values[i].z -= meanZ;
  }

  return;
}

void CudaIntegrator::subtractCenterOfMassMotion(
    CudaContainer<double4> &values) {
  if (!m_RemovedMotions[0] && !m_RemovedMotions[1] && !m_RemovedMotions[2])
    return;

  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      CenterOfMassMotionPartialSumsKernel<numThreads>
      <<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_CenterOfMassPartialSums.getDeviceArray().data(),
          values.getDeviceArray().data(),
          m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
          numAtoms));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 4>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_CenterOfMass.getDeviceArray().data(),
          m_CenterOfMassPartialSums.getDeviceArray().data(), numBlocks));

  cudaCheckLaunch(
      SubtractCenterOfMassMotionKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          values.getDeviceArray().data(),
          m_CenterOfMass.getDeviceArray().data(), numAtoms, m_RemovedMotions[0],
          m_RemovedMotions[1], m_RemovedMotions[2]));

  return;
}

bool CudaIntegrator::areEnergiesDueAfterStep(void) const {
  if (m_EnergyChangeTolerance > 0.0)
    return true;

  // The high-frequency correction of a report also needs the energy of the step
  // before it.
  for (std::size_t i = 0; i < m_Subscribers.size(); i++) {
    if (m_Subscribers[i]->needsEnergies() &&
        (this->isSubscriberDueAfterStep(i, 1) ||
         this->isSubscriberDueAfterStep(i, 2))) {
      return true;
    }
  }

  return false;
}

__global__ static void UpdateAverageTemperatureKernel(
    double *__restrict__ averageTemperatureEstimators,
    const double *__restrict__ kineticEnergyEstimators,
    const int numDegreesOfFreedom, const double kBoltz, const int step) {
  if (threadIdx.x < 2) {
    const double s = static_cast<double>(step + 1);
    const double ndegf = static_cast<double>(numDegreesOfFreedom);
    const double temperature =
        kineticEnergyEstimators[threadIdx.x] / (0.5 * ndegf * kBoltz);
    averageTemperatureEstimators[threadIdx.x] +=
        (temperature - averageTemperatureEstimators[threadIdx.x]) / s;
  }

  return;
}

void CudaIntegrator::updateAverageTemperature(void) {
  cudaCheckLaunch(UpdateAverageTemperatureKernel<<<1, 32, 0, *m_Stream>>>(
      m_AverageTemperatureEstimators.getDeviceArray().data(),
      m_KineticEnergyEstimators.getDeviceArray().data(), m_NumDegreesOfFreedom,
      charmm::constants::kBoltz, m_AverageTemperatureWindowSize));

  m_AverageTemperatureWindowSize++;

  return;
}

__global__ static void UpdateHighFrequencyTermsKernel(
    double *__restrict__ highFrequencyTerms,
    const double *__restrict__ kineticEnergyEstimators,
    const double *__restrict__ potentialEnergy, const bool energiesComputed,
    const bool totalEnergyComputed) {
  if (threadIdx.x == 0) {
    const double onStepKineticEnergy = kineticEnergyEstimators[1];
    const double laterKineticEnergy = kineticEnergyEstimators[3];
    const double kineticEnergyOld = highFrequencyTerms[3];
    const double kineticEnergyOld2 = highFrequencyTerms[4];

    highFrequencyTerms[0] = 0.5 * (laterKineticEnergy + kineticEnergyOld);
    if (totalEnergyComputed) {
      const double energy = *potentialEnergy;
      highFrequencyTerms[1] = (kineticEnergyOld - onStepKineticEnergy +
                               highFrequencyTerms[5] - energy) /
                                  3.0 +
                              (kineticEnergyOld2 - laterKineticEnergy) / 12.0;
      highFrequencyTerms[2] =
          energy + onStepKineticEnergy + highFrequencyTerms[1];
    }

    highFrequencyTerms[4] = kineticEnergyOld;
    highFrequencyTerms[3] = laterKineticEnergy;
    if (energiesComputed)
      highFrequencyTerms[5] = *potentialEnergy;
  }

  return;
}

void CudaIntegrator::updateHighFrequencyTerms(const bool energiesComputed) {
  // The corrected total energy needs the potential energies of this step and of
  // the one before it.
  const bool totalEnergyComputed = energiesComputed && m_HasPotentialEnergyOld;

  cudaCheckLaunch(UpdateHighFrequencyTermsKernel<<<1, 32, 0, *m_Stream>>>(
      m_HighFrequencyTerms.getDeviceArray().data(),
      m_KineticEnergyEstimators.getDeviceArray().data(),
      m_Context->getPotentialEnergy().getDeviceArray().data(), energiesComputed,
      totalEnergyComputed));

  m_HasPotentialEnergyOld = energiesComputed;

  if (m_EnergyChangeTolerance > 0.0 && totalEnergyComputed) {
    m_HighFrequencyTerms.transferToHost(*m_Stream);
    const double kineticEnergy = m_HighFrequencyTerms[0];
    const double totalEnergy = m_HighFrequencyTerms[2];

    // The window still counts the steps before this one, so this step is at
    // least the third since the averages were reset.
    if (m_HasTotalEnergyOld && m_AverageTemperatureWindowSize >= 2 &&
        std::abs(totalEnergy - m_TotalEnergyOld) >
            std::max(m_EnergyChangeTolerance, 0.1 * kineticEnergy)) {
      APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                      "Total energy change exceeded " +
                          std::to_string(m_EnergyChangeTolerance) +
                          " kcal/mol and 10% of the kinetic energy in step " +
                          std::to_string(m_TotNumSteps + 1ULL) +
                          ": previous energy " +
                          std::to_string(m_TotalEnergyOld) +
                          ", current energy " + std::to_string(totalEnergy) +
                          ", kinetic energy " + std::to_string(kineticEnergy));
    }

    m_TotalEnergyOld = totalEnergy;
    m_HasTotalEnergyOld = true;
  } else {
    m_HasTotalEnergyOld = false;
  }

  return;
}

__global__ static void RunStartHighFrequencyTermsKernel(
    double *__restrict__ highFrequencyTerms,
    const double *__restrict__ kineticEnergyEstimators,
    const double *__restrict__ potentialEnergy, const bool energiesComputed,
    const bool hasKineticEnergyHistory) {
  if (threadIdx.x == 0) {
    const double onStepKineticEnergy = kineticEnergyEstimators[1];
    const double earlierKineticEnergy = kineticEnergyEstimators[2];
    const double laterKineticEnergy = kineticEnergyEstimators[3];
    const double work = highFrequencyTerms[6];

    // The work of the forces over one step estimates the energies of the steps
    // before the start. The history holds none of them: the latest step, if
    // any, ends at the starting state.
    const double kineticEnergyOld2 = earlierKineticEnergy + work;

    highFrequencyTerms[0] = 0.5 * (laterKineticEnergy + earlierKineticEnergy);

    if (energiesComputed) {
      const double energy = *potentialEnergy;
      const double potentialEnergyOld = energy - work;
      highFrequencyTerms[1] = (earlierKineticEnergy - onStepKineticEnergy +
                               potentialEnergyOld - energy) /
                                  3.0 +
                              (kineticEnergyOld2 - laterKineticEnergy) / 12.0;
      highFrequencyTerms[2] =
          energy + onStepKineticEnergy + highFrequencyTerms[1];
    }

    // The first step of the run follows the starting state. It needs the
    // kinetic energies of that state when no step came before, and a computed
    // potential energy of that state is the one of the step before it.
    if (!hasKineticEnergyHistory) {
      highFrequencyTerms[3] = laterKineticEnergy;
      highFrequencyTerms[4] = earlierKineticEnergy;
    }
    if (energiesComputed)
      highFrequencyTerms[5] = *potentialEnergy;
  }

  return;
}

void CudaIntegrator::computeRunStartHighFrequencyTerms(
    const bool energiesComputed) {
  cudaCheckLaunch(RunStartHighFrequencyTermsKernel<<<1, 32, 0, *m_Stream>>>(
      m_HighFrequencyTerms.getDeviceArray().data(),
      m_KineticEnergyEstimators.getDeviceArray().data(),
      m_Context->getPotentialEnergy().getDeviceArray().data(), energiesComputed,
      m_HasKineticEnergyHistory));

  m_HasKineticEnergyHistory = true;
  m_HasPotentialEnergyOld = m_HasPotentialEnergyOld || energiesComputed;

  return;
}

__global__ static void UpdateSinglePrecisionCoordinatesKernel(
    float4 *__restrict__ xyzq, const double4 *__restrict__ coordsCharges,
    const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    xyzq[i].x = static_cast<float>(coordsCharges[i].x);
    xyzq[i].y = static_cast<float>(coordsCharges[i].y);
    xyzq[i].z = static_cast<float>(coordsCharges[i].z);
  }

  return;
}

void CudaIntegrator::updateSinglePrecisionCoordinates(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(UpdateSinglePrecisionCoordinatesKernel<<<
                      numBlocks, numThreads, 0, *m_Stream>>>(
      m_Context->getCoordinatesChargesSP().getDeviceArray().data(),
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(), numAtoms));

  return;
}

double CudaIntegrator::computeTotalMass(void) const {
  APOCHARMM_REQUIRE(
      m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must be set before computing the total mass");

  const CudaContainer<double4> &velMass =
      m_Context->getVelocitiesInverseMasses();
  velMass.transferToHost(*m_Stream);

  double totalMass = 0.0;
  for (std::size_t i = 0; i < velMass.size(); i++)
    totalMass += (1.0 / velMass[i].w);

  return totalMass;
}

void CudaIntegrator::reportIfNeeded(Timer &outputTimer) {
  // The schedule counts the steps completed since each subscriber's run began
  // rather than since this propagate() call.
  for (std::size_t i = 0; i < m_Subscribers.size(); i++) {
    // The frequency is read here, so a change takes effect at once. A
    // subscriber with frequency zero reports only through onPropagationEnd().
    const int reportFrequency = m_Subscribers[i]->getReportFrequency();
    if (reportFrequency == 0)
      continue;

    const std::optional<unsigned long long int> &runStart =
        m_Subscribers[i]->getStartStep();

    APOCHARMM_REQUIRE(runStart.has_value() && *runStart <= m_TotNumSteps,
                      ApoCharmmErrorCode::NotInitialized,
                      "Subscriber run origin is missing or later than the "
                      "completed step count");

    const unsigned long long int stepsSinceRunStart = m_TotNumSteps - *runStart;
    if (stepsSinceRunStart %
            static_cast<unsigned long long int>(reportFrequency) ==
        0ULL) {
      outputTimer.start();
      m_Subscribers[i]->update();
      outputTimer.stop();
    }
  }

  return;
}

int CudaIntegrator::wrapCurrentPropagatedStep(
    const unsigned long long int propagatedStep) {
  constexpr unsigned long long int WRAP_MODULUS =
      static_cast<unsigned long long int>(std::numeric_limits<int>::max()) +
      1ULL;
  return static_cast<int>(propagatedStep % WRAP_MODULUS);
}

bool CudaIntegrator::isSubscriberDueAfterStep(
    const std::size_t i, const unsigned long long int stepsAhead) const {
  // The step in progress completes step m_TotNumSteps + 1, the count that
  // reportIfNeeded() tests next.
  const std::optional<unsigned long long int> &runStart =
      m_Subscribers[i]->getStartStep();
  const int reportFrequency = m_Subscribers[i]->getReportFrequency();

  return (runStart.has_value() && reportFrequency > 0 &&
          (m_TotNumSteps + stepsAhead - *runStart) %
                  static_cast<unsigned long long int>(reportFrequency) ==
              0ULL);
}

void CudaIntegrator::requirePressure(void) const {
  APOCHARMM_REQUIRE(m_PressureCalculator.hasPressure(),
                    ApoCharmmErrorCode::NotInitialized,
                    "No pressure has been computed since the integrator was "
                    "last initialized; set a pressure frequency or attach a "
                    "subscriber that needs pressure");
  return;
}

void CudaIntegrator::requireAveragePressure(void) const {
  APOCHARMM_REQUIRE(
      m_PressureCalculator.getAverageWindowSize() > 0,
      ApoCharmmErrorCode::NotInitialized,
      "No pressure has been averaged since the averages were last reset");

  return;
}

__global__ static void NeighborListHeuristicKernel(
    int *__restrict__ updateFlag, const double4 *__restrict__ coordsCharges,
    const double4 *__restrict__ neighborListCoords, const int numAtoms,
    const double halfBufferSquared) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    const double dx = coordsCharges[i].x - neighborListCoords[i].x;
    const double dy = coordsCharges[i].y - neighborListCoords[i].y;
    const double dz = coordsCharges[i].z - neighborListCoords[i].z;
    if (dx * dx + dy * dy + dz * dz > halfBufferSquared)
      *updateFlag = 1;
  }

  return;
}

bool CudaIntegrator::hasAtomLeftNeighborListBuffer(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  // Two atoms that each moved by less than half the buffer are still within the
  // cutoff of the list if they are within ctofnb now.
  const double halfBuffer = 0.5 * (static_cast<double>(m_Context->getCutoff()) -
                                   static_cast<double>(m_Context->getCtofnb()));

  cudaCheck(cudaMemsetAsync(m_NeighborListUpdateFlag.getDeviceArray().data(), 0,
                            sizeof(int), *m_Stream));
  cudaCheckLaunch(
      NeighborListHeuristicKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_NeighborListUpdateFlag.getDeviceArray().data(),
          m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
          m_NeighborListCoords.getDeviceArray().data(), numAtoms,
          halfBuffer * halfBuffer));
  m_NeighborListUpdateFlag.transferToHost(*m_Stream);

  return (m_NeighborListUpdateFlag[0] != 0);
}

void CudaIntegrator::resetHighFrequencyTerms(void) {
  m_HighFrequencyTerms.setToValue(0.0);
  m_HasKineticEnergyHistory = false;
  m_HasPotentialEnergyOld = false;
  m_HasTotalEnergyOld = false;
  return;
}
