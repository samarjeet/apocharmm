// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II, Samarjeet Prasad
//
// ENDLICENSE

#include "CudaLangevinPistonIntegrator.h"

#include "ApoCharmmError.h"
#include "Constants.h"
#include "CurandStateString.h"
#include "RestartIO.h"
#include "cuda_utils.h"

#include <cmath>
#include <cstddef>

CudaLangevinPistonIntegrator::CudaLangevinPistonIntegrator(
    const double timeStep)
    : CudaLeapFrogIntegrator(timeStep), m_UsingNoseHooverThermostat(false),
      m_NoseHooverThermostat(), m_CoordsDeltaPredicted(),
      m_LangevinPistonBarostat(), m_KineticEnergyEstimatorsPredicted(),
      m_CrystalEnergies(), m_HasCrystalKineticEnergyHistory(false),
      m_HasCrystalPotentialEnergyOld(false),
      m_MaxPredictorCorrectorIterations(3) {
  m_NoseHooverThermostat.setStream(m_Stream);
  m_LangevinPistonBarostat.setStream(m_Stream);
  m_KineticEnergyEstimatorsPredicted.resize(4);
  m_CrystalEnergies.resize(6);
  m_CrystalEnergies.setToValue(0.0);
}

void CudaLangevinPistonIntegrator::setReferenceTemperature(
    const double referenceTemperature) {
  CudaLeapFrogIntegrator::setReferenceTemperature(referenceTemperature);

  // The random forces of the piston depend on the temperature.
  if (m_LangevinPistonBarostat.getDegreesOfFreedom() != -1)
    this->setPistonFriction(m_LangevinPistonBarostat.getFriction());

  return;
}

void CudaLangevinPistonIntegrator::useNoseHooverThermostat(
    const bool usingNoseHooverThermostat) {
  this->requireCurrentState();
  m_UsingNoseHooverThermostat = usingNoseHooverThermostat;
  return;
}

void CudaLangevinPistonIntegrator::setThermostatMass(const double mass) {
  this->requireCurrentState();
  m_NoseHooverThermostat.setMass(mass);
  return;
}

void CudaLangevinPistonIntegrator::setThermostatPosition(
    const double position) {
  this->requireCurrentState();
  m_NoseHooverThermostat.setPosition(position);
  return;
}

void CudaLangevinPistonIntegrator::setThermostatVelocity(
    const double velocity) {
  this->requireCurrentState();
  m_NoseHooverThermostat.setVelocity(velocity);
  return;
}

void CudaLangevinPistonIntegrator::setThermostatVelocityOld(
    const double velocityOld) {
  this->requireCurrentState();
  m_NoseHooverThermostat.setVelocityOld(velocityOld);
  return;
}

void CudaLangevinPistonIntegrator::setThermostatForce(const double force) {
  this->requireCurrentState();
  m_NoseHooverThermostat.setForce(force);
  return;
}

void CudaLangevinPistonIntegrator::setThermostatForceOld(
    const double forceOld) {
  this->requireCurrentState();
  m_NoseHooverThermostat.setForceOld(forceOld);
  return;
}

void CudaLangevinPistonIntegrator::setMaxPredictorCorrectorIterations(
    const int maxPredictorCorrectorIterations) {
  this->requireCurrentState();

  APOCHARMM_REQUIRE(
      maxPredictorCorrectorIterations > 0, ApoCharmmErrorCode::InvalidArgument,
      "Maximum predictor-corrector iterations must be positive; observed " +
          std::to_string(maxPredictorCorrectorIterations));

  m_MaxPredictorCorrectorIterations = maxPredictorCorrectorIterations;

  return;
}

void CudaLangevinPistonIntegrator::setReferencePressureTensor(
    const std::vector<double> &referencePressureTensor) {
  this->requireCurrentState();
  m_LangevinPistonBarostat.setReferencePressureTensor(referencePressureTensor);
  return;
}

void CudaLangevinPistonIntegrator::useConstantSurfaceTension(
    const bool usingConstantSurfaceTension) {
  this->requireCurrentState();
  m_LangevinPistonBarostat.useConstantSurfaceTension(
      usingConstantSurfaceTension);
  return;
}

void CudaLangevinPistonIntegrator::setSurfaceTension(
    const double surfaceTension) {
  this->requireCurrentState();
  m_LangevinPistonBarostat.setSurfaceTension(surfaceTension);
  return;
}

void CudaLangevinPistonIntegrator::setNumSurfaces(const int numSurfaces) {
  this->requireCurrentState();
  m_LangevinPistonBarostat.setNumSurfaces(numSurfaces);
  return;
}

void CudaLangevinPistonIntegrator::setPistonMass(
    const std::vector<double> &mass) {
  this->requireCurrentState();

  APOCHARMM_REQUIRE(m_LangevinPistonBarostat.getDegreesOfFreedom() > 0,
                    ApoCharmmErrorCode::NotInitialized,
                    "Attach a CharmmContext with a crystal type before setting "
                    "the Langevin piston mass");

  m_LangevinPistonBarostat.setMass(mass);

  // The random forces of the piston depend on its masses.
  this->setPistonFriction(m_LangevinPistonBarostat.getFriction());

  return;
}

void CudaLangevinPistonIntegrator::setPistonRngSeed(const std::uint64_t seed) {
  this->requireCurrentState();
  m_LangevinPistonBarostat.setRngSeed(seed);
  m_LangevinPistonBarostat.initializeRng();
  return;
}

void CudaLangevinPistonIntegrator::setRngSequencePos(
    const unsigned long long int rngSequencePos) {
  this->requireCurrentState();
  m_LangevinPistonBarostat.setRngSequencePos(rngSequencePos);
  m_LangevinPistonBarostat.initializeRng();
  return;
}

void CudaLangevinPistonIntegrator::setRngStates(
    const std::string &rngStateString) {
  this->requireCurrentState();

  APOCHARMM_REQUIRE(
      m_LangevinPistonBarostat.getDegreesOfFreedom() > 0,
      ApoCharmmErrorCode::NotInitialized,
      "Attach a CharmmContext with a crystal type before setting RNG states");

  unsigned long long int pos = 0;
  std::vector<curandStatePhilox4_32_10_t> states;
  apo::curand_states_from_string(pos, states, rngStateString);

  APOCHARMM_REQUIRE(
      states.size() == static_cast<std::size_t>(
                           m_LangevinPistonBarostat.getDegreesOfFreedom()),
      ApoCharmmErrorCode::InvalidArgument,
      "RNG state count must match Langevin piston degrees of "
      "freedom; expected " +
          std::to_string(m_LangevinPistonBarostat.getDegreesOfFreedom()) +
          ", observed " + std::to_string(states.size()));

  m_LangevinPistonBarostat.setRngStateData(pos, states);

  return;
}

void CudaLangevinPistonIntegrator::setPistonFriction(const double pgamma) {
  this->requireCurrentState();

  APOCHARMM_REQUIRE(m_LangevinPistonBarostat.getDegreesOfFreedom() > 0,
                    ApoCharmmErrorCode::NotInitialized,
                    "Attach a CharmmContext with a crystal type before setting "
                    "the Langevin piston friction");

  m_LangevinPistonBarostat.setFriction(pgamma, m_ReferenceTemperature,
                                       m_TimeStep);

  return;
}

const char *CudaLangevinPistonIntegrator::getIntegratorName(void) const {
  return "CudaLangevinPistonIntegrator";
}

bool CudaLangevinPistonIntegrator::usingNoseHooverThermostat(void) const {
  this->requireCurrentState();
  return m_UsingNoseHooverThermostat;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getThermostatMass(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &mass = m_NoseHooverThermostat.getMass();
  mass.transferToHost(*m_Stream);
  return mass;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getThermostatPosition(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &position = m_NoseHooverThermostat.getPosition();
  position.transferToHost(*m_Stream);
  return position;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getThermostatVelocity(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &velocity = m_NoseHooverThermostat.getVelocity();
  velocity.transferToHost(*m_Stream);
  return velocity;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getThermostatVelocityOld(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &velocityOld =
      m_NoseHooverThermostat.getVelocityOld();
  velocityOld.transferToHost(*m_Stream);
  return velocityOld;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getThermostatForce(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &force = m_NoseHooverThermostat.getForce();
  force.transferToHost(*m_Stream);
  return force;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getThermostatForceOld(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &forceOld = m_NoseHooverThermostat.getForceOld();
  forceOld.transferToHost(*m_Stream);
  return forceOld;
}

int CudaLangevinPistonIntegrator::getMaxPredictorCorrectorIterations(
    void) const {
  this->requireCurrentState();
  return m_MaxPredictorCorrectorIterations;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getReferencePressureTensor(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &referencePressureTensor =
      m_LangevinPistonBarostat.getReferencePressureTensor();
  referencePressureTensor.transferToHost(*m_Stream);
  return referencePressureTensor;
}

bool CudaLangevinPistonIntegrator::usingConstantSurfaceTension(void) const {
  this->requireCurrentState();
  return m_LangevinPistonBarostat.usingConstantSurfaceTension();
}

double CudaLangevinPistonIntegrator::getSurfaceTension(void) const {
  this->requireCurrentState();
  return m_LangevinPistonBarostat.getSurfaceTension();
}

int CudaLangevinPistonIntegrator::getNumSurfaces(void) const {
  this->requireCurrentState();
  return m_LangevinPistonBarostat.getNumSurfaces();
}

CRYSTAL CudaLangevinPistonIntegrator::getCrystalType(void) const {
  return (m_Context == nullptr) ? CRYSTAL::UNSET : m_Context->getCrystalType();
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonMass(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &mass = m_LangevinPistonBarostat.getMass();
  mass.transferToHost(*m_Stream);
  return mass;
}

double CudaLangevinPistonIntegrator::getPistonFriction(void) const {
  this->requireCurrentState();
  return m_LangevinPistonBarostat.getFriction();
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonPosition(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &position =
      m_LangevinPistonBarostat.getPosition();
  position.transferToHost(*m_Stream);
  return position;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonPositionHalfStep(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &positionHalfStep =
      m_LangevinPistonBarostat.getPositionHalfStep();
  positionHalfStep.transferToHost(*m_Stream);
  return positionHalfStep;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonVelocity(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &velocity =
      m_LangevinPistonBarostat.getVelocity();
  velocity.transferToHost(*m_Stream);
  return velocity;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonDelta(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &delta = m_LangevinPistonBarostat.getDelta();
  delta.transferToHost(*m_Stream);
  return delta;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonDeltaOld(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &deltaOld =
      m_LangevinPistonBarostat.getDeltaOld();
  deltaOld.transferToHost(*m_Stream);
  return deltaOld;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonDeltaPredicted(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &deltaPredicted =
      m_LangevinPistonBarostat.getDeltaPredicted();
  deltaPredicted.transferToHost(*m_Stream);
  return deltaPredicted;
}

const CudaContainer<double> &
CudaLangevinPistonIntegrator::getPistonPressureDifference(void) const {
  this->requireCurrentState();
  const CudaContainer<double> &pressureDifference =
      m_LangevinPistonBarostat.getPressureDifference();
  pressureDifference.transferToHost(*m_Stream);
  return pressureDifference;
}

std::uint64_t CudaLangevinPistonIntegrator::getPistonRngSeed(void) const {
  this->requireCurrentState();
  return m_LangevinPistonBarostat.getRngSeed();
}

unsigned long long int
CudaLangevinPistonIntegrator::getRngSequencePos(void) const {
  this->requireCurrentState();
  return m_LangevinPistonBarostat.getRngSequencePos();
}

std::string CudaLangevinPistonIntegrator::getRngStates(void) const {
  this->requireCurrentState();

  APOCHARMM_REQUIRE(m_LangevinPistonBarostat.getDegreesOfFreedom() > 0,
                    ApoCharmmErrorCode::NotInitialized,
                    "Attach a CharmmContext with a crystal type before "
                    "retrieving RNG states");

  return m_LangevinPistonBarostat.getRngStates();
}

double CudaLangevinPistonIntegrator::getCrystalTotalEnergy(void) const {
  m_CrystalEnergies.transferToHost(*m_Stream);
  return m_CrystalEnergies[0];
}

double CudaLangevinPistonIntegrator::getCrystalPotentialEnergy(void) const {
  m_CrystalEnergies.transferToHost(*m_Stream);
  return m_CrystalEnergies[1];
}

double CudaLangevinPistonIntegrator::getCrystalTemperature(void) const {
  m_CrystalEnergies.transferToHost(*m_Stream);
  return m_CrystalEnergies[2];
}

double CudaLangevinPistonIntegrator::estimateThermostatMass(void) const {
  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "CharmmContext must be set before estimating the "
                    "thermostat mass");

  return CudaNoseHooverThermostat::estimateMass(this->computeTotalMass());
}

double CudaLangevinPistonIntegrator::estimatePistonMass(void) const {
  APOCHARMM_REQUIRE(
      m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must be set before estimating the Langevin piston mass");

  return CudaLangevinPistonBarostat::estimateMass(this->computeTotalMass());
}

void CudaLangevinPistonIntegrator::initializeImpl(void) {
  APOCHARMM_REQUIRE(
      m_Context->getNumFixedAtoms() == 0, ApoCharmmErrorCode::NotImplemented,
      "CudaLangevinPistonIntegrator does not support fixed atoms; fixed atoms "
      "do not work for constant-pressure simulations");

  const int oldPistonDof = m_LangevinPistonBarostat.getDegreesOfFreedom();

  try {
    const int requiredPistonDof = this->computePistonDegreesOfFreedom();
    if (oldPistonDof != requiredPistonDof) {
      // Publish the derived size before calling guarded helpers; the barostat
      // sizes every crystal-sized array before any helper can use it.
      m_LangevinPistonBarostat.setDegreesOfFreedom(requiredPistonDof);
      this->resetAverages();
    }

    // A new trajectory starts with the heat bath at rest.
    m_NoseHooverThermostat.reset();
    m_CrystalEnergies.setToValue(0.0);

    // The friction factors follow the friction, the temperature, the time step,
    // and the masses.
    this->setPistonFriction(m_LangevinPistonBarostat.getFriction());
    m_LangevinPistonBarostat.initializeRng();

    CudaLeapFrogIntegrator::initializeImpl();
  } catch (...) {
    // A partially rebuilt layout must not be observable. The next initialize()
    // then reallocates all crystal-sized state. A failed reinitialization of
    // the current layout keeps that layout and its configuration.
    if (m_LangevinPistonBarostat.getDegreesOfFreedom() != oldPistonDof)
      m_LangevinPistonBarostat.setDegreesOfFreedom(-1);

    throw;
  }

  return;
}

__global__ static void PredictorCorrectorKernel(
    double4 *__restrict__ coordsCharges, double4 *__restrict__ velMass,
    double4 *__restrict__ coordsDeltaPredicted,
    const double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ coordsRef, const int numAtoms,
    const double *__restrict__ thermostatVelocity,
    const double *__restrict__ crystalFactor,
    const double *__restrict__ crystalFactorHalfStep,
    const bool usingNoseHooverThermostat, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double fact = 0.5 / timeStep;

  const double lpFactX = timeStep * crystalFactor[0];
  const double lpFactY = timeStep * crystalFactor[1];
  const double lpFactZ = timeStep * crystalFactor[2];
  const double nhFact = (usingNoseHooverThermostat)
                            ? timeStep * timeStep * thermostatVelocity[0]
                            : 0.0;

  for (int i = index; i < numAtoms; i += stride) {
    const double onStepVelocityX =
        fact * (coordsDeltaOld[i].x + coordsDeltaPredicted[i].x);
    const double onStepVelocityY =
        fact * (coordsDeltaOld[i].y + coordsDeltaPredicted[i].y);
    const double onStepVelocityZ =
        fact * (coordsDeltaOld[i].z + coordsDeltaPredicted[i].z);

    // v(t+ dt/2)*dt = [v(t-dt/2)*dt + f(t)*dt^2/m] - h.(t)/h(t)*v(t)*dt^2
    coordsDeltaPredicted[i].x =
        coordsDelta[i].x - (nhFact + lpFactX) * onStepVelocityX;
    coordsDeltaPredicted[i].y =
        coordsDelta[i].y - (nhFact + lpFactY) * onStepVelocityY;
    coordsDeltaPredicted[i].z =
        coordsDelta[i].z - (nhFact + lpFactZ) * onStepVelocityZ;

    velMass[i].x = onStepVelocityX;
    velMass[i].y = onStepVelocityY;
    velMass[i].z = onStepVelocityZ;

    const double halfStepPositionX =
        0.5 * (coordsRef[i].x + coordsCharges[i].x);
    const double halfStepPositionY =
        0.5 * (coordsRef[i].y + coordsCharges[i].y);
    const double halfStepPositionZ =
        0.5 * (coordsRef[i].z + coordsCharges[i].z);

    const double scaledCrystalVelocityX =
        crystalFactorHalfStep[0] * halfStepPositionX;
    const double scaledCrystalVelocityY =
        crystalFactorHalfStep[1] * halfStepPositionY;
    const double scaledCrystalVelocityZ =
        crystalFactorHalfStep[2] * halfStepPositionZ;

    coordsCharges[i].x =
        coordsRef[i].x + coordsDeltaPredicted[i].x + scaledCrystalVelocityX;
    coordsCharges[i].y =
        coordsRef[i].y + coordsDeltaPredicted[i].y + scaledCrystalVelocityY;
    coordsCharges[i].z =
        coordsRef[i].z + coordsDeltaPredicted[i].z + scaledCrystalVelocityZ;
  }

  return;
}

__global__ static void ApplyBarostatToReferenceCoordsKernel(
    double4 *__restrict__ coordsRef, const double4 *__restrict__ coordsCharges,
    const int numAtoms, const double *__restrict__ crystalFactorHalfStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    const double halfStepPositionX =
        0.5 * (coordsRef[i].x + coordsCharges[i].x);
    const double halfStepPositionY =
        0.5 * (coordsRef[i].y + coordsCharges[i].y);
    const double halfStepPositionZ =
        0.5 * (coordsRef[i].z + coordsCharges[i].z);

    const double scaledCrystalVelocityX =
        crystalFactorHalfStep[0] * halfStepPositionX;
    const double scaledCrystalVelocityY =
        crystalFactorHalfStep[1] * halfStepPositionY;
    const double scaledCrystalVelocityZ =
        crystalFactorHalfStep[2] * halfStepPositionZ;

    coordsRef[i].x += scaledCrystalVelocityX;
    coordsRef[i].y += scaledCrystalVelocityY;
    coordsRef[i].z += scaledCrystalVelocityZ;
  }

  return;
}

__global__ static void UpdateCrystalEnergiesKernel(
    double *__restrict__ crystalEnergies,
    const double *__restrict__ kineticEnergyEstimators,
    const double *__restrict__ highFrequencyTerms,
    const double *__restrict__ potentialEnergy,
    const double *__restrict__ thermostatMass,
    const double *__restrict__ thermostatPosition,
    const double *__restrict__ thermostatVelocity,
    const double *__restrict__ referencePressureTensor,
    const double *__restrict__ boxDimensions,
    const double *__restrict__ pistonInverseMass,
    const double *__restrict__ pistonVelocity,
    const double *__restrict__ pistonDelta,
    const double *__restrict__ pistonDeltaOld, const int pistonDegreesOfFreedom,
    const double referenceKineticEnergy, const double volumeFactor,
    const double surfaceEnergy, const double boxProduct, const double kBoltz,
    const bool usingConstantSurfaceTension,
    const bool usingNoseHooverThermostat, const bool energiesComputed,
    const bool hasKineticEnergyHistory, const bool hasPotentialEnergyOld,
    const double timeStep) {
  if (threadIdx.x == 0) {
    const double timeStep2 = timeStep * timeStep;

    // The potential energy of the piston: the reference pressure times the
    // volume minus the target surface tension times the area.
    const double referencePressure =
        usingConstantSurfaceTension
            ? referencePressureTensor[8]
            : (referencePressureTensor[0] + referencePressureTensor[4] +
               referencePressureTensor[8]) /
                  3.0;
    double crystalPotentialEnergy =
        volumeFactor * referencePressure - surfaceEnergy;

    // The kinetic energies of the piston's on-step velocities and of its latest
    // and previous displacements.
    double pistonKineticEnergy = 0.0;
    double laterPistonKineticEnergy = 0.0;
    double earlierPistonKineticEnergy = 0.0;
    for (int i = 0; i < pistonDegreesOfFreedom; i++) {
      const double mass =
          (pistonInverseMass[i] > 0.0) ? 1.0 / pistonInverseMass[i] : 0.0;
      pistonKineticEnergy += 0.5 * mass * pistonVelocity[i] * pistonVelocity[i];
      laterPistonKineticEnergy +=
          0.5 * mass * pistonDelta[i] * pistonDelta[i] / timeStep2;
      earlierPistonKineticEnergy +=
          0.5 * mass * pistonDeltaOld[i] * pistonDeltaOld[i] / timeStep2;
    }

    crystalEnergies[2] = 2.0 * pistonKineticEnergy /
                         (kBoltz * static_cast<double>(pistonDegreesOfFreedom));

    // The high-frequency correction of the extended system. The first step of a
    // trajectory completes the energies that the run start estimated, with the
    // work of the volume change.
    const double onStepKineticEnergy = kineticEnergyEstimators[1];
    const double laterKineticEnergy =
        kineticEnergyEstimators[3] + laterPistonKineticEnergy;
    double kineticEnergyOld = crystalEnergies[3];
    double kineticEnergyOld2 = crystalEnergies[4];
    double potentialEnergyOld = crystalEnergies[5];
    if (!hasKineticEnergyHistory) {
      const double volumeRatio =
          boxDimensions[0] * boxDimensions[1] * boxDimensions[2] / boxProduct;
      const double energyDifference =
          crystalPotentialEnergy -
          volumeFactor * volumeRatio * referencePressure;
      potentialEnergyOld += crystalPotentialEnergy + energyDifference;
      kineticEnergyOld2 += earlierPistonKineticEnergy - energyDifference;
      kineticEnergyOld = highFrequencyTerms[4] + earlierPistonKineticEnergy;
    }

    const bool correctionComputed = energiesComputed && hasPotentialEnergyOld;
    double correction = 0.0;
    if (correctionComputed) {
      correction =
          (kineticEnergyOld - onStepKineticEnergy - pistonKineticEnergy +
           potentialEnergyOld - *potentialEnergy - crystalPotentialEnergy) /
              3.0 +
          (kineticEnergyOld2 - laterKineticEnergy) / 12.0;
    }

    crystalEnergies[4] = kineticEnergyOld;
    crystalEnergies[3] = laterKineticEnergy;
    if (energiesComputed)
      crystalEnergies[5] = *potentialEnergy + crystalPotentialEnergy;

    // The heat bath stores 2 K_ref times its position as potential energy.
    const double crystalKineticEnergy =
        pistonKineticEnergy +
        0.5 * *thermostatMass * *thermostatVelocity * *thermostatVelocity;
    crystalPotentialEnergy +=
        2.0 * referenceKineticEnergy * *thermostatPosition;
    crystalEnergies[1] = crystalPotentialEnergy;

    // With the heat bath, the total energy has no correction.
    if (energiesComputed && (usingNoseHooverThermostat || correctionComputed)) {
      crystalEnergies[0] = *potentialEnergy + crystalKineticEnergy +
                           crystalPotentialEnergy + onStepKineticEnergy +
                           (usingNoseHooverThermostat ? 0.0 : correction);
    }
  }

  return;
}

void CudaLangevinPistonIntegrator::propagateOneStepImpl(void) {
  APOCHARMM_REQUIRE(
      m_Context->getNumFixedAtoms() == 0, ApoCharmmErrorCode::NotImplemented,
      "CudaLangevinPistonIntegrator does not support fixed atoms; fixed atoms "
      "do not work for constant-pressure simulations");

  const double referenceKineticEnergy =
      0.5 * static_cast<double>(m_NumDegreesOfFreedom) *
      charmm::constants::kBoltz * m_ReferenceTemperature;

  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  const std::vector<double> startBoxDimensions = m_Context->getBoxDimensions();
  m_LangevinPistonBarostat.setBoxDimensions(startBoxDimensions);

  const double volume = m_Context->getVolume();

  // The step moves the atoms by the displacement that the step before it, or
  // the start-up, computed, and corrects the displacement and the coordinates
  // with the heat bath and with the piston, which the pressure of the
  // coordinates that step evaluated drives and which also scales the box.
  this->applyCoordsDelta();
  if (m_UsingNoseHooverThermostat)
    m_NoseHooverThermostat.saveOldState();

  m_LangevinPistonBarostat.computePressureDifference(
      m_PressureCalculator.getPressureTensor(),
      m_Context->getVelocitiesInverseMasses(), m_CoordsDelta, volume,
      m_TimeStep);

  copy_DtoD_async<double4>(m_CoordsDelta.getDeviceArray().data(),
                           m_CoordsDeltaPredicted.getDeviceArray().data(),
                           numAtoms, *m_Stream);

  for (int iter = 0; iter < m_MaxPredictorCorrectorIterations; iter++) {
    m_LangevinPistonBarostat.updateBarostat(volume, m_Context->getCrystalType(),
                                            m_TimeStep);

    if (m_UsingNoseHooverThermostat) {
      this->computeKineticEnergies(m_KineticEnergyEstimatorsPredicted,
                                   m_CoordsDelta, m_CoordsDeltaOld);

      m_NoseHooverThermostat.updateThermostat(
          m_KineticEnergyEstimatorsPredicted, referenceKineticEnergy,
          m_UsingLegacyTemperature, m_TimeStep);
    }

    cudaCheckLaunch(
        PredictorCorrectorKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
            m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
            m_CoordsDeltaPredicted.getDeviceArray().data(),
            m_CoordsDelta.getDeviceArray().data(),
            m_CoordsDeltaOld.getDeviceArray().data(),
            m_CoordsRef.getDeviceArray().data(), numAtoms,
            m_NoseHooverThermostat.getVelocity().getDeviceArray().data(),
            m_LangevinPistonBarostat.getCrystalFactor().getDeviceArray().data(),
            m_LangevinPistonBarostat.getCrystalFactorHalfStep()
                .getDeviceArray()
                .data(),
            m_UsingNoseHooverThermostat, m_TimeStep));

    m_LangevinPistonBarostat.updatePressureDifference(
        m_Context->getVelocitiesInverseMasses(), m_CoordsDeltaPredicted, volume,
        m_TimeStep);
  }

  m_LangevinPistonBarostat.acceptPrediction();

  if (m_UsingHolonomicConstraints) {
    // The scaled coordinates are constrained, then the reference coordinates
    // are scaled the same way and constrained against them, so that the
    // displacement excludes the affine scaling.
    m_HolonomicConstraint->handleHolonomicConstraints(
        m_CoordsRef.getDeviceArray().data(), false);

    cudaCheckLaunch(ApplyBarostatToReferenceCoordsKernel<<<
                        numBlocks, numThreads, 0, *m_Stream>>>(
        m_CoordsRef.getDeviceArray().data(),
        m_Context->getCoordinatesChargesDP().getDeviceArray().data(), numAtoms,
        m_LangevinPistonBarostat.getCrystalFactorHalfStep()
            .getDeviceArray()
            .data()));

    // The constraint routine moves the context coordinates against the
    // reference it is given. Swapping the two device arrays makes it move the
    // scaled reference coordinates against the constrained ones, so these
    // pointers are taken before the swap and restore the arrays after it.
    double4 *tmp0 =
        m_Context->getCoordinatesChargesDP().getDeviceArray().data();
    double4 *tmp1 = m_CoordsRef.getDeviceArray().data();
    m_Context->getCoordinatesChargesDP().getDeviceArray().assignData(tmp1);

    m_HolonomicConstraint->handleHolonomicConstraints(tmp0, false);

    m_CoordsRef.getDeviceArray().assignData(tmp1);
    m_Context->getCoordinatesChargesDP().getDeviceArray().assignData(tmp0);

    this->updateCoordsDeltaAfterHolonomicConstraint(m_CoordsDeltaPredicted);
  }

  copy_DtoD_async<double4>(m_CoordsDeltaPredicted.getDeviceArray().data(),
                           m_CoordsDelta.getDeviceArray().data(), numAtoms,
                           *m_Stream);

  this->computeOnStepVelocities();
  this->computeKineticEnergies(m_KineticEnergyEstimatorsPredicted,
                               m_CoordsDelta, m_CoordsDeltaOld);

  if (m_UsingNoseHooverThermostat) {
    m_NoseHooverThermostat.updateThermostat(
        m_KineticEnergyEstimatorsPredicted, referenceKineticEnergy,
        m_UsingLegacyTemperature, m_TimeStep);
  }

  // The energies of the extended system use the volume, the bath position, and
  // the potential energy of the coordinates that the correction starts from,
  // which the high-frequency terms keep when the step before, or the run start,
  // computed it. The bath position then advances.
  const double surfaceEnergy =
      static_cast<double>(m_LangevinPistonBarostat.getNumSurfaces()) *
      m_LangevinPistonBarostat.getSurfaceTension() *
      charmm::constants::surfaceTensionFactor * charmm::constants::atmosp *
      volume / startBoxDimensions[2];
  cudaCheckLaunch(UpdateCrystalEnergiesKernel<<<1, 32, 0, *m_Stream>>>(
      m_CrystalEnergies.getDeviceArray().data(),
      m_KineticEnergyEstimatorsPredicted.getDeviceArray().data(),
      m_HighFrequencyTerms.getDeviceArray().data(),
      m_HighFrequencyTerms.getDeviceArray().data() + 5,
      m_NoseHooverThermostat.getMass().getDeviceArray().data(),
      m_NoseHooverThermostat.getPosition().getDeviceArray().data(),
      m_NoseHooverThermostat.getVelocity().getDeviceArray().data(),
      m_LangevinPistonBarostat.getReferencePressureTensor()
          .getDeviceArray()
          .data(),
      m_LangevinPistonBarostat.getBoxDimensions().getDeviceArray().data(),
      m_LangevinPistonBarostat.getInverseMass().getDeviceArray().data(),
      m_LangevinPistonBarostat.getVelocity().getDeviceArray().data(),
      m_LangevinPistonBarostat.getDelta().getDeviceArray().data(),
      m_LangevinPistonBarostat.getDeltaOld().getDeviceArray().data(),
      m_LangevinPistonBarostat.getDegreesOfFreedom(), referenceKineticEnergy,
      volume * charmm::constants::atmosp, surfaceEnergy,
      startBoxDimensions[0] * startBoxDimensions[1] * startBoxDimensions[2],
      charmm::constants::kBoltz,
      m_LangevinPistonBarostat.usingConstantSurfaceTension(),
      m_UsingNoseHooverThermostat, m_HasPotentialEnergyOld,
      m_HasCrystalKineticEnergyHistory, m_HasCrystalPotentialEnergyOld,
      m_TimeStep));
  m_HasCrystalKineticEnergyHistory = true;
  m_HasCrystalPotentialEnergyOld = m_HasPotentialEnergyOld;

  if (m_UsingNoseHooverThermostat)
    m_NoseHooverThermostat.updatePosition(m_TimeStep);

  const CudaContainer<double> &boxDimensions =
      m_LangevinPistonBarostat.getBoxDimensions();
  boxDimensions.transferToHost(*m_Stream);

  bool hasValidBox = true;
  for (const double boxLength : boxDimensions.getHostArray())
    hasValidBox = hasValidBox && std::isfinite(boxLength) && boxLength > 0.0;

  if (!hasValidBox) {
    const CudaContainer<double> &pressure =
        m_PressureCalculator.getPressureScalar();
    pressure.transferToHost(*m_Stream);
    APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                    "Langevin piston produced invalid box dimensions in step " +
                        std::to_string(m_TotNumSteps + 1ULL) + ": (" +
                        std::to_string(boxDimensions[0]) + ", " +
                        std::to_string(boxDimensions[1]) + ", " +
                        std::to_string(boxDimensions[2]) +
                        ") angstroms, from (" +
                        std::to_string(startBoxDimensions[0]) + ", " +
                        std::to_string(startBoxDimensions[1]) + ", " +
                        std::to_string(startBoxDimensions[2]) +
                        ") angstroms at a pressure of " +
                        std::to_string(pressure[0]) + " atm");
  }

  m_Context->setBoxDimensions(boxDimensions.getHostArray());

  this->prepareStep();
  this->computeStepForces();
  const bool energiesDue = this->areEnergiesDueAfterStep();

  this->updatePositions();

  if (m_UsingHolonomicConstraints) {
    // JEG260107: Need sync here, otherwise race condition? I don't get it
    // either...
    cudaCheck(cudaStreamSynchronize(*m_Stream));

    this->applyHolonomicConstraints(true);
    this->updateCoordsDeltaAfterHolonomicConstraint(m_CoordsDelta);
  }

  // The pressure of the step's two half-step displacements, before the piston
  // corrects the new one, drives the piston at the start of the next step and
  // is the reported pressure.
  this->computeStepPressure();

  // The temperature that the step reports and averages also comes from the
  // uncorrected displacement and its velocities, which the first pass of the
  // next step's corrector uses.
  this->computeOnStepVelocities();
  this->computeKineticEnergies(m_KineticEnergyEstimators, m_CoordsDelta,
                               m_CoordsDeltaOld);
  this->updateHighFrequencyTerms(energiesDue);
  this->updateAverageTemperature();

  this->finishStep();

  return;
}

void CudaLangevinPistonIntegrator::resizeAtomArrays(const int numAtoms) {
  CudaLeapFrogIntegrator::resizeAtomArrays(numAtoms);
  m_CoordsDeltaPredicted.resize(numAtoms);
  m_LangevinPistonBarostat.setNumAtoms(numAtoms);
  return;
}

void CudaLangevinPistonIntegrator::removeCenterOfMassMotion(void) {
  CudaLeapFrogIntegrator::removeCenterOfMassMotion();

  if (m_UsingNoseHooverThermostat)
    m_NoseHooverThermostat.reset();

  return;
}

__global__ static void
StartCrystalEnergiesKernel(double *__restrict__ crystalEnergies,
                           const double *__restrict__ kineticEnergyEstimators,
                           const double *__restrict__ highFrequencyTerms,
                           const double *__restrict__ potentialEnergy,
                           const bool energiesComputed) {
  if (threadIdx.x == 0) {
    // The work of the forces over one step estimates the energies of the steps
    // before the start.
    const double work = highFrequencyTerms[6];
    crystalEnergies[4] = kineticEnergyEstimators[2] + work;
    if (energiesComputed)
      crystalEnergies[5] = *potentialEnergy - work;
  }

  return;
}

void CudaLangevinPistonIntegrator::computeRunStartState(
    const bool energiesNeeded, const bool pressureNeeded) {
  const bool startsTrajectory = !m_HasKineticEnergyHistory;

  // The piston correction of the first step needs the pressure of the starting
  // state. The step before computed it, but initialization, restart loading,
  // and a start from changed coordinates or velocities forget it.
  const bool pressureMissing = !m_PressureCalculator.hasPressure();

  CudaLeapFrogIntegrator::computeRunStartState(
      energiesNeeded, pressureNeeded || pressureMissing);

  if (startsTrajectory) {
    cudaCheckLaunch(StartCrystalEnergiesKernel<<<1, 32, 0, *m_Stream>>>(
        m_CrystalEnergies.getDeviceArray().data(),
        m_KineticEnergyEstimators.getDeviceArray().data(),
        m_HighFrequencyTerms.getDeviceArray().data(),
        m_Context->getPotentialEnergy().getDeviceArray().data(),
        energiesNeeded));
    cudaCheck(cudaStreamSynchronize(*m_Stream));

    m_HasCrystalKineticEnergyHistory = false;
    m_HasCrystalPotentialEnergyOld = energiesNeeded;
  }

  return;
}

void CudaLangevinPistonIntegrator::requireCurrentState(void) const {
  if (m_Context == nullptr)
    return;

  APOCHARMM_REQUIRE(this->computePistonDegreesOfFreedom() ==
                        m_LangevinPistonBarostat.getDegreesOfFreedom(),
                    ApoCharmmErrorCode::NotInitialized,
                    "Langevin piston state does not match the context crystal "
                    "type; reinitialize the integrator");

  return;
}

bool CudaLangevinPistonIntegrator::isPressureDueAfterStep(void) const {
  return true;
}

bool CudaLangevinPistonIntegrator::areEnergiesDueAfterStep(void) const {
  if (CudaIntegrator::areEnergiesDueAfterStep())
    return true;

  if (m_UsingNoseHooverThermostat)
    return false;

  // Without the heat bath, the correction at the start of a reported step also
  // needs the energy of the step two before the report.
  for (std::size_t i = 0; i < m_Subscribers.size(); i++) {
    if (m_Subscribers[i]->needsEnergies() &&
        this->isSubscriberDueAfterStep(i, 3)) {
      return true;
    }
  }

  return false;
}

std::string CudaLangevinPistonIntegrator::getRestartKind(void) const {
  return "LANGEVIN_PISTON";
}

void CudaLangevinPistonIntegrator::validateRestartSnapshot(
    const apo::RestartSnapshot &snapshot) const {
  // HDOT holds one compact displacement per piston degree of freedom; CHARMM
  // zeroes the remaining entries.
  for (int i = m_LangevinPistonBarostat.getDegreesOfFreedom(); i < 6; i++) {
    APOCHARMM_REQUIRE(
        snapshot.hdot[i] == 0.0, ApoCharmmErrorCode::NotImplemented,
        "Restart contains unsupported cell-displacement components");
  }

  // Native files may retain dormant thermostat state after the caller has
  // disabled the thermostat. Restore that state without changing the setting.
  // JEG261102: I think we should probably allow this. I can't imagine a case
  // where a user would want to do this, but I don't think it should be
  // disallowed.
  APOCHARMM_REQUIRE(!snapshot.nativeKind.empty() ||
                        m_UsingNoseHooverThermostat ||
                        (snapshot.pnhv == 0.0 && snapshot.pnhf == 0.0),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Restart contains Nose-Hoover thermostat state but the "
                    "configured Langevin piston has its thermostat disabled");

  return;
}

void CudaLangevinPistonIntegrator::restoreRestartRng(
    const apo::RestartSnapshot &snapshot) {
  if (!snapshot.hasNativeRng) {
    // CHARMM uses another generator. Keep the configured apoCHARMM seed and
    // start a new sequence instead of interpreting CHARMM's state.
    m_LangevinPistonBarostat.setRngSequencePos(0);
    m_LangevinPistonBarostat.initializeRng();
    return;
  }

  unsigned long long int position = 0;
  std::vector<curandStatePhilox4_32_10_t> states;
  apo::curand_states_from_string(position, states, snapshot.rngState);
  APOCHARMM_REQUIRE(
      states.size() == static_cast<std::size_t>(
                           m_LangevinPistonBarostat.getDegreesOfFreedom()),
      ApoCharmmErrorCode::InvalidArgument,
      "Restart RNG state count must match the piston degrees of freedom");

  m_LangevinPistonBarostat.setRngSeed(snapshot.rngSeed);
  m_LangevinPistonBarostat.setRngStateData(position, states);

  return;
}

void CudaLangevinPistonIntegrator::restoreRestartExtendedState(
    const apo::RestartSnapshot &snapshot) {
  m_LangevinPistonBarostat.setDelta(std::vector<double>(
      snapshot.hdot.begin(),
      snapshot.hdot.begin() + m_LangevinPistonBarostat.getDegreesOfFreedom()));
  m_NoseHooverThermostat.setPosition(snapshot.pnh);
  m_NoseHooverThermostat.setVelocity(snapshot.pnhv);
  m_NoseHooverThermostat.setForce(snapshot.pnhf);
  return;
}

int CudaLangevinPistonIntegrator::computePistonDegreesOfFreedom(void) const {
  APOCHARMM_REQUIRE(m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
                    "Langevin piston requires an attached CharmmContext");

  m_Context->requireCrystalBox();

  switch (m_Context->getCrystalType()) {
  case CRYSTAL::CUBIC:
    return 1;
  case CRYSTAL::TETRAGONAL:
    return 2;
  case CRYSTAL::ORTHORHOMBIC:
    return 3;
  default:
    APOCHARMM_THROW(ApoCharmmErrorCode::NotInitialized,
                    "Crystal type must be configured before this operation");
  }
}
