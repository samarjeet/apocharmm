// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II, Samarjeet Prasad
//
// ENDLICENSE

#include "CudaNoseHooverIntegrator.h"

#include "ApoCharmmError.h"
#include "Constants.h"
#include "RestartIO.h"
#include "cuda_utils.h"

#include <array>
#include <string>

CudaNoseHooverIntegrator::CudaNoseHooverIntegrator(const double timeStep)
    : CudaLeapFrogIntegrator(timeStep), m_NoseHooverThermostat(),
      m_CoordsDeltaPredicted(), m_KineticEnergyEstimatorsPredicted(),
      m_CrystalEnergies(), m_MaxPredictorCorrectorIterations(3) {
  m_NoseHooverThermostat.setStream(m_Stream);
  m_KineticEnergyEstimatorsPredicted.resize(4);
  m_CrystalEnergies.resize(2);
  m_CrystalEnergies.setToValue(0.0);
}

void CudaNoseHooverIntegrator::setThermostatMass(const double mass) {
  m_NoseHooverThermostat.setMass(mass);
  return;
}

void CudaNoseHooverIntegrator::setThermostatPosition(const double position) {
  m_NoseHooverThermostat.setPosition(position);
  return;
}

void CudaNoseHooverIntegrator::setThermostatVelocity(const double velocity) {
  m_NoseHooverThermostat.setVelocity(velocity);
  return;
}

void CudaNoseHooverIntegrator::setThermostatVelocityOld(
    const double velocityOld) {
  m_NoseHooverThermostat.setVelocityOld(velocityOld);
  return;
}

void CudaNoseHooverIntegrator::setThermostatForce(const double force) {
  m_NoseHooverThermostat.setForce(force);
  return;
}

void CudaNoseHooverIntegrator::setThermostatForceOld(const double forceOld) {
  m_NoseHooverThermostat.setForceOld(forceOld);
  return;
}

void CudaNoseHooverIntegrator::setMaxPredictorCorrectorIterations(
    const int maxPredictorCorrectorIterations) {
  APOCHARMM_REQUIRE(
      maxPredictorCorrectorIterations > 0, ApoCharmmErrorCode::InvalidArgument,
      "Maximum predictor-corrector iterations must be positive; observed " +
          std::to_string(maxPredictorCorrectorIterations));

  m_MaxPredictorCorrectorIterations = maxPredictorCorrectorIterations;

  return;
}

const char *CudaNoseHooverIntegrator::getIntegratorName(void) const {
  return "CudaNoseHooverIntegrator";
}

const CudaContainer<double> &
CudaNoseHooverIntegrator::getThermostatMass(void) const {
  const CudaContainer<double> &mass = m_NoseHooverThermostat.getMass();
  mass.transferToHost(*m_Stream);
  return mass;
}

const CudaContainer<double> &
CudaNoseHooverIntegrator::getThermostatPosition(void) const {
  const CudaContainer<double> &position = m_NoseHooverThermostat.getPosition();
  position.transferToHost(*m_Stream);
  return position;
}

const CudaContainer<double> &
CudaNoseHooverIntegrator::getThermostatVelocity(void) const {
  const CudaContainer<double> &velocity = m_NoseHooverThermostat.getVelocity();
  velocity.transferToHost(*m_Stream);
  return velocity;
}

const CudaContainer<double> &
CudaNoseHooverIntegrator::getThermostatVelocityOld(void) const {
  const CudaContainer<double> &velocityOld =
      m_NoseHooverThermostat.getVelocityOld();
  velocityOld.transferToHost(*m_Stream);
  return velocityOld;
}

const CudaContainer<double> &
CudaNoseHooverIntegrator::getThermostatForce(void) const {
  const CudaContainer<double> &force = m_NoseHooverThermostat.getForce();
  force.transferToHost(*m_Stream);
  return force;
}

const CudaContainer<double> &
CudaNoseHooverIntegrator::getThermostatForceOld(void) const {
  const CudaContainer<double> &forceOld = m_NoseHooverThermostat.getForceOld();
  forceOld.transferToHost(*m_Stream);
  return forceOld;
}

int CudaNoseHooverIntegrator::getMaxPredictorCorrectorIterations(void) const {
  return m_MaxPredictorCorrectorIterations;
}

double CudaNoseHooverIntegrator::getCrystalTotalEnergy(void) const {
  m_CrystalEnergies.transferToHost(*m_Stream);
  return m_CrystalEnergies[0];
}

double CudaNoseHooverIntegrator::getCrystalPotentialEnergy(void) const {
  m_CrystalEnergies.transferToHost(*m_Stream);
  return m_CrystalEnergies[1];
}

double CudaNoseHooverIntegrator::estimateThermostatMass(void) const {
  APOCHARMM_REQUIRE(
      m_Context != nullptr, ApoCharmmErrorCode::NotInitialized,
      "CharmmContext must be set before estimating the thermostat mass");

  return CudaNoseHooverThermostat::estimateMass(this->computeTotalMass());
}

void CudaNoseHooverIntegrator::initializeImpl(void) {
  // A new trajectory starts with the heat bath at rest.
  m_NoseHooverThermostat.reset();
  m_CrystalEnergies.setToValue(0.0);

  CudaLeapFrogIntegrator::initializeImpl();

  return;
}

__global__ static void PredictorCorrectorKernel(
    double4 *__restrict__ coordsCharges, double4 *__restrict__ velMass,
    double4 *__restrict__ coordsDeltaPredicted,
    const double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ coordsRef, const int numAtoms,
    const double *__restrict__ thermostatVelocity, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double fact = 0.5 / timeStep;

  for (int i = index; i < numAtoms; i += stride) {
    const double onStepVelocityX =
        fact * (coordsDeltaOld[i].x + coordsDeltaPredicted[i].x);
    const double onStepVelocityY =
        fact * (coordsDeltaOld[i].y + coordsDeltaPredicted[i].y);
    const double onStepVelocityZ =
        fact * (coordsDeltaOld[i].z + coordsDeltaPredicted[i].z);
    const double nhFact = timeStep * timeStep * thermostatVelocity[0];

    coordsDeltaPredicted[i].x = coordsDelta[i].x - nhFact * onStepVelocityX;
    coordsDeltaPredicted[i].y = coordsDelta[i].y - nhFact * onStepVelocityY;
    coordsDeltaPredicted[i].z = coordsDelta[i].z - nhFact * onStepVelocityZ;

    velMass[i].x = onStepVelocityX;
    velMass[i].y = onStepVelocityY;
    velMass[i].z = onStepVelocityZ;

    coordsCharges[i].x = coordsRef[i].x + coordsDeltaPredicted[i].x;
    coordsCharges[i].y = coordsRef[i].y + coordsDeltaPredicted[i].y;
    coordsCharges[i].z = coordsRef[i].z + coordsDeltaPredicted[i].z;
  }

  return;
}

__global__ static void
UpdateCrystalEnergiesKernel(double *__restrict__ crystalEnergies,
                            const double *__restrict__ kineticEnergyEstimators,
                            const double *__restrict__ potentialEnergy,
                            const double *__restrict__ thermostatMass,
                            const double *__restrict__ thermostatPosition,
                            const double *__restrict__ thermostatVelocity,
                            const double referenceKineticEnergy,
                            const bool energiesComputed) {
  if (threadIdx.x == 0) {
    // The heat bath stores 2 K_ref times its position as potential energy.
    const double bathPotentialEnergy =
        2.0 * referenceKineticEnergy * *thermostatPosition;
    const double bathKineticEnergy =
        0.5 * *thermostatMass * *thermostatVelocity * *thermostatVelocity;

    crystalEnergies[1] = bathPotentialEnergy;
    if (energiesComputed) {
      crystalEnergies[0] = *potentialEnergy + kineticEnergyEstimators[1] +
                           bathKineticEnergy + bathPotentialEnergy;
    }
  }

  return;
}

void CudaNoseHooverIntegrator::propagateOneStepImpl(void) {
  const double referenceKineticEnergy =
      0.5 * static_cast<double>(m_NumDegreesOfFreedom) *
      charmm::constants::kBoltz * m_ReferenceTemperature;

  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  // The step moves the atoms by the displacement that the step before it, or
  // the start-up, computed, and corrects the displacement and the coordinates
  // with the heat bath.
  this->applyCoordsDelta();
  m_NoseHooverThermostat.saveOldState();

  copy_DtoD_async<double4>(m_CoordsDelta.getDeviceArray().data(),
                           m_CoordsDeltaPredicted.getDeviceArray().data(),
                           numAtoms, *m_Stream);

  for (int iter = 0; iter < m_MaxPredictorCorrectorIterations; iter++) {
    this->computeKineticEnergies(m_KineticEnergyEstimatorsPredicted,
                                 m_CoordsDelta, m_CoordsDeltaOld);

    m_NoseHooverThermostat.updateThermostat(
        m_KineticEnergyEstimatorsPredicted, referenceKineticEnergy,
        m_UsingLegacyTemperature, m_TimeStep);

    cudaCheckLaunch(
        PredictorCorrectorKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
            m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
            m_CoordsDeltaPredicted.getDeviceArray().data(),
            m_CoordsDelta.getDeviceArray().data(),
            m_CoordsDeltaOld.getDeviceArray().data(),
            m_CoordsRef.getDeviceArray().data(), numAtoms,
            m_NoseHooverThermostat.getVelocity().getDeviceArray().data(),
            m_TimeStep));
  }

  if (m_UsingHolonomicConstraints) {
    this->applyHolonomicConstraints(false);
    this->updateCoordsDeltaAfterHolonomicConstraint(m_CoordsDeltaPredicted);
  }

  copy_DtoD_async<double4>(m_CoordsDeltaPredicted.getDeviceArray().data(),
                           m_CoordsDelta.getDeviceArray().data(), numAtoms,
                           *m_Stream);

  this->computeOnStepVelocities();
  this->computeKineticEnergies(m_KineticEnergyEstimatorsPredicted,
                               m_CoordsDelta, m_CoordsDeltaOld);

  m_NoseHooverThermostat.updateThermostat(m_KineticEnergyEstimatorsPredicted,
                                          referenceKineticEnergy,
                                          m_UsingLegacyTemperature, m_TimeStep);

  // The energies of the extended system use the potential energy of the
  // coordinates that the correction starts from, which the high-frequency terms
  // keep when the step before, or the run start, computed it, and the bath
  // position, which then advances.
  cudaCheckLaunch(UpdateCrystalEnergiesKernel<<<1, 32, 0, *m_Stream>>>(
      m_CrystalEnergies.getDeviceArray().data(),
      m_KineticEnergyEstimatorsPredicted.getDeviceArray().data(),
      m_HighFrequencyTerms.getDeviceArray().data() + 5,
      m_NoseHooverThermostat.getMass().getDeviceArray().data(),
      m_NoseHooverThermostat.getPosition().getDeviceArray().data(),
      m_NoseHooverThermostat.getVelocity().getDeviceArray().data(),
      referenceKineticEnergy, m_HasPotentialEnergyOld));
  m_NoseHooverThermostat.updatePosition(m_TimeStep);

  this->prepareStep();
  const bool pressureDue = this->computeStepForces();
  const bool energiesDue = this->areEnergiesDueAfterStep();

  this->updatePositions();

  if (m_UsingHolonomicConstraints) {
    // JEG250506: Need sync here, otherwise race condition? I don't get it
    // either...
    cudaCheck(cudaStreamSynchronize(*m_Stream));

    this->applyHolonomicConstraints(pressureDue);
    this->updateCoordsDeltaAfterHolonomicConstraint(m_CoordsDelta);
  }

  // The pressure uses the step's displacement before the heat bath corrects it.
  if (pressureDue)
    this->computeStepPressure();

  // The temperature that the step reports and averages also comes from the
  // uncorrected displacement and its velocities, which the first pass of the
  // next step's heat bath uses.
  this->computeOnStepVelocities();
  this->computeKineticEnergies(m_KineticEnergyEstimators, m_CoordsDelta,
                               m_CoordsDeltaOld);
  this->updateHighFrequencyTerms(energiesDue);
  this->updateAverageTemperature();

  this->finishStep();

  return;
}

void CudaNoseHooverIntegrator::resizeAtomArrays(const int numAtoms) {
  CudaLeapFrogIntegrator::resizeAtomArrays(numAtoms);
  m_CoordsDeltaPredicted.resize(numAtoms);
  return;
}

void CudaNoseHooverIntegrator::removeCenterOfMassMotion(void) {
  CudaLeapFrogIntegrator::removeCenterOfMassMotion();
  m_NoseHooverThermostat.reset();
  return;
}

std::string CudaNoseHooverIntegrator::getRestartKind(void) const {
  return "NOSE_HOOVER";
}

void CudaNoseHooverIntegrator::validateRestartSnapshot(
    const apo::RestartSnapshot &snapshot) const {
  APOCHARMM_REQUIRE(
      (snapshot.hdot == std::array<double, 6>{}),
      ApoCharmmErrorCode::InvalidArgument,
      "A fixed-cell Nose-Hoover integrator cannot restore moving-cell state");
  return;
}

void CudaNoseHooverIntegrator::restoreRestartExtendedState(
    const apo::RestartSnapshot &snapshot) {
  m_NoseHooverThermostat.setPosition(snapshot.pnh);
  m_NoseHooverThermostat.setVelocity(snapshot.pnhv);
  m_NoseHooverThermostat.setForce(snapshot.pnhf);
  return;
}
