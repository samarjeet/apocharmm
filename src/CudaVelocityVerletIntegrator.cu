// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II, Antti-Pekka Hynninen, Samarjeet Prasad
//
// ENDLICENSE

#include "CudaVelocityVerletIntegrator.h"

#include "ApoCharmmError.h"
#include "RestartIO.h"
#include "cuda_utils.h"
#include "gpu_utils.h"

#include <array>
#include <filesystem>
#include <string>
#include <vector_functions.h>

CudaVelocityVerletIntegrator::CudaVelocityVerletIntegrator(
    const double timeStep)
    : CudaIntegrator(timeStep), m_CoordsDelta(), m_KickedVelocities() {}

const char *CudaVelocityVerletIntegrator::getIntegratorName(void) const {
  return "CudaVelocityVerletIntegrator";
}

const CudaContainer<double4> &
CudaVelocityVerletIntegrator::getCoordsDelta(void) const {
  m_CoordsDelta.transferToHost(*m_Stream);
  return m_CoordsDelta;
}

__global__ static void HalfKickKernel(double4 *__restrict__ velMass,
                                      const double *__restrict__ forces,
                                      const int forceStride, const int numAtoms,
                                      const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    const double fact = 0.5 * timeStep * velMass[i].w;

    velMass[i].x -= fact * forces[0 * forceStride + i];
    velMass[i].y -= fact * forces[1 * forceStride + i];
    velMass[i].z -= fact * forces[2 * forceStride + i];
  }

  return;
}

void CudaVelocityVerletIntegrator::initializeImpl(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheck(cudaMemsetAsync(m_CoordsDelta.getDeviceArray().data(), 0,
                            numAtoms * sizeof(double4), *m_Stream));

  // CHARMM starts velocity Verlet this way. With holonomic constraints, it
  // constrains the starting coordinates and takes one constrained step that the
  // step counter does not count. Without them, it kicks the velocities by half
  // a step, as if they belonged half a step before the coordinates.
  if (m_UsingHolonomicConstraints) {
    copy_DtoD_async<double4>(
        m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
        m_CoordsRef.getDeviceArray().data(), numAtoms, *m_Stream);
    m_HolonomicConstraint->handleHolonomicConstraints(
        m_CoordsRef.getDeviceArray().data(), false);
    this->updateSinglePrecisionCoordinates();
    copy_DtoD_async<double4>(
        m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
        m_CoordsRef.getDeviceArray().data(), numAtoms, *m_Stream);
    cudaCheck(cudaStreamSynchronize(*m_Stream));

    m_Context->calculateForces();

    this->updatePositions();
    this->applyHolonomicConstraints();
    this->updateSinglePrecisionCoordinates();
    cudaCheck(cudaStreamSynchronize(*m_Stream));

    m_Context->calculateForces();

    this->updateVelocities();
  } else {
    m_Context->calculateForces();

    cudaCheckLaunch(HalfKickKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
        m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
        m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms,
        m_TimeStep));
  }

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

void CudaVelocityVerletIntegrator::initializeFromRestartFileImpl(
    const std::filesystem::path &rstFilePath) {
  const int numAtoms = m_Context->getNumAtoms();
  const apo::RestartSnapshot snapshot =
      apo::ReadRestartFile(rstFilePath, numAtoms);

  m_Context->requireCrystalBox();

  APOCHARMM_REQUIRE(
      snapshot.crystal == m_Context->getCrystalType(),
      ApoCharmmErrorCode::InvalidArgument,
      "Restart crystal type does not match the configured CharmmContext");

  APOCHARMM_REQUIRE(snapshot.nativeKind.empty() ||
                        snapshot.nativeKind == "VELOCITY_VERLET",
                    ApoCharmmErrorCode::InvalidArgument,
                    "Restart was written by a different apoCHARMM integrator");

  // CHARMM recomputes NDEGF from its own setup after reading a restart file, so
  // only files written by apoCHARMM must match.
  APOCHARMM_REQUIRE(snapshot.nativeKind.empty() ||
                        snapshot.degreesOfFreedom == m_NumDegreesOfFreedom,
                    ApoCharmmErrorCode::InvalidArgument,
                    "Restart NDEGF does not match the integrator's degrees of "
                    "freedom; expected " +
                        std::to_string(m_NumDegreesOfFreedom) + ", observed " +
                        std::to_string(snapshot.degreesOfFreedom));

  APOCHARMM_REQUIRE((snapshot.hdot == std::array<double, 6>{}) &&
                        snapshot.pnhv == 0.0 && snapshot.pnhf == 0.0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "This integrator cannot restore the piston or Nose-Hoover "
                    "thermostat state of the restart file");

  // The velocity Verlet layout holds the coordinates before the last step, and
  // the leapfrog layout the displacement to the next coordinates. The
  // displacement into the current coordinates is 2 dt v minus that one, as for
  // constant-energy leapfrog dynamics.
  const bool holdsOldCoordinates = (snapshot.dynamicsType == -1);
  const double leapFrogFactor = 2.0 * m_TimeStep;

  CudaContainer<double4> &coordinates = m_Context->getCoordinatesChargesDP();
  CudaContainer<double4> &velocities = m_Context->getVelocitiesInverseMasses();
  coordinates.transferToHost();
  velocities.transferToHost();
  m_CoordsDelta.transferToHost();
  for (int i = 0; i < numAtoms; i++) {
    coordinates[i].x = snapshot.coordinates[i][0];
    coordinates[i].y = snapshot.coordinates[i][1];
    coordinates[i].z = snapshot.coordinates[i][2];
    velocities[i].x = snapshot.velocities[i][0];
    velocities[i].y = snapshot.velocities[i][1];
    velocities[i].z = snapshot.velocities[i][2];
    m_CoordsDelta[i].x =
        holdsOldCoordinates ? snapshot.coordinates[i][0] - snapshot.deltas[i][0]
                            : leapFrogFactor * snapshot.velocities[i][0] -
                                  snapshot.deltas[i][0];
    m_CoordsDelta[i].y =
        holdsOldCoordinates ? snapshot.coordinates[i][1] - snapshot.deltas[i][1]
                            : leapFrogFactor * snapshot.velocities[i][1] -
                                  snapshot.deltas[i][1];
    m_CoordsDelta[i].z =
        holdsOldCoordinates ? snapshot.coordinates[i][2] - snapshot.deltas[i][2]
                            : leapFrogFactor * snapshot.velocities[i][2] -
                                  snapshot.deltas[i][2];
  }

  m_Context->setBoxDimensions(
      {snapshot.box[0], snapshot.box[1], snapshot.box[2]});

  // The running temperature average continues over the file's window. The file
  // holds the average of one estimator, which both averages continue from.
  this->resetAverages();
  if (snapshot.heatingSteps > 0) {
    m_AverageTemperatureWindowSize = snapshot.heatingSteps;
    m_AverageTemperatureEstimators.setToValue(snapshot.averageTemperature);
  }

  m_TotNumSteps = snapshot.completedSteps;
  m_NumSteps = snapshot.requestedSteps;
  m_StepsSinceNeighborListUpdate = 0;

  coordinates.transferToDevice();
  velocities.transferToDevice();
  m_CoordsDelta.transferToDevice();

  this->updateSinglePrecisionCoordinates();
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  if (snapshot.nativeKind.empty() && snapshot.heatingSteps == 0) {
    // A CHARMM restart written with JHSTRT=0 asks for a fresh start. The
    // neighbor list still describes the pre-restart coordinates and
    // calculateForces() does not rebuild it, so rebuild it first.
    m_Context->resetNeighborList();
    this->initialize();
  }

  return;
}

void CudaVelocityVerletIntegrator::propagateOneStepImpl(void) {
  const int numAtoms = m_Context->getNumAtoms();

  this->updateNeighborListIfDue();
  this->removeCenterOfMassMotionIfDue(m_TotNumSteps);

  copy_DtoD_async<double4>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsRef.getDeviceArray().data(), numAtoms, *m_Stream);

  // The step evaluates the forces at its new coordinates, so a subscriber
  // reports the energies and the pressure of those coordinates.
  const bool energiesDue = this->areEnergiesDueAfterStep();
  const bool pressureDue = this->isPressureDueAfterStep();

  this->updatePositions();
  this->applyHolonomicConstraints();
  this->updateSinglePrecisionCoordinates();
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  m_Context->calculateForces(false, energiesDue, pressureDue);

  this->updateVelocities();
  this->computeKineticEnergies(false);
  this->updateHighFrequencyTerms(energiesDue);
  this->updateAverageTemperature();

  if (pressureDue) {
    this->computePressure();
    m_PressureCalculator.updateAverages();
  }

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

void CudaVelocityVerletIntegrator::resizeAtomArrays(const int numAtoms) {
  CudaIntegrator::resizeAtomArrays(numAtoms);
  m_CoordsDelta.resize(numAtoms);
  m_KickedVelocities.resize(numAtoms);
  return;
}

void CudaVelocityVerletIntegrator::removeCenterOfMassMotion(void) {
  this->subtractCenterOfMassMotion(m_Context->getVelocitiesInverseMasses());
  return;
}

void CudaVelocityVerletIntegrator::computeRunStartState(
    const bool energiesNeeded, const bool pressureNeeded) {
  // Velocities that no step produced, such as loaded ones, can have components
  // along the constraints. Velocities that satisfy them, such as those of the
  // last step, do not change.
  if (m_UsingHolonomicConstraints) {
    m_HolonomicConstraint->removeVelocityAlongHolonomicConstraints(
        m_Context->getVelocitiesInverseMasses().getDeviceArray().data());
  }

  // The first kick of the run needs the forces at the starting coordinates,
  // which may have changed since the last step.
  m_Context->calculateForces(false, energiesNeeded, pressureNeeded);

  // A run that continues earlier steps has their kinetic energies and needs
  // nothing else unless a starting subscriber reports the starting state.
  if (m_HasKineticEnergyHistory && !energiesNeeded && !pressureNeeded)
    return;

  this->computeKineticEnergies(true);
  this->computeRunStartHighFrequencyTerms(energiesNeeded);

  if (pressureNeeded)
    this->computePressure();

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

__global__ static void PositionUpdateKernel(
    double4 *__restrict__ coordsCharges, double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ velMass, const double *__restrict__ forces,
    const int forceStride, const int numAtoms, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    const double fact = 0.5 * timeStep * timeStep * velMass[i].w;

    coordsDelta[i].x =
        timeStep * velMass[i].x - fact * forces[0 * forceStride + i];
    coordsDelta[i].y =
        timeStep * velMass[i].y - fact * forces[1 * forceStride + i];
    coordsDelta[i].z =
        timeStep * velMass[i].z - fact * forces[2 * forceStride + i];

    coordsCharges[i].x += coordsDelta[i].x;
    coordsCharges[i].y += coordsDelta[i].y;
    coordsCharges[i].z += coordsDelta[i].z;
  }

  return;
}

void CudaVelocityVerletIntegrator::updatePositions(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(PositionUpdateKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsDelta.getDeviceArray().data(),
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms,
      m_TimeStep));

  return;
}

void CudaVelocityVerletIntegrator::applyHolonomicConstraints(void) {
  if (!m_UsingHolonomicConstraints)
    return;

  // The half-step velocities are recomputed from the constrained displacements,
  // which corrects them by the constraint displacement over the time step, so
  // the constraint routine leaves the velocities alone.
  m_HolonomicConstraint->handleHolonomicConstraints(
      m_CoordsRef.getDeviceArray().data(), false);

  return;
}

__global__ static void VelocityUpdateKernel(
    double4 *__restrict__ coordsDelta, double4 *__restrict__ velMass,
    const double4 *__restrict__ coordsCharges,
    const double4 *__restrict__ coordsRef, const double *__restrict__ forces,
    const int forceStride, const int numAtoms, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double invTimeStep = 1.0 / timeStep;

  for (int i = index; i < numAtoms; i += stride) {
    coordsDelta[i].x = coordsCharges[i].x - coordsRef[i].x;
    coordsDelta[i].y = coordsCharges[i].y - coordsRef[i].y;
    coordsDelta[i].z = coordsCharges[i].z - coordsRef[i].z;

    const double fact = 0.5 * timeStep * velMass[i].w;

    velMass[i].x =
        invTimeStep * coordsDelta[i].x - fact * forces[0 * forceStride + i];
    velMass[i].y =
        invTimeStep * coordsDelta[i].y - fact * forces[1 * forceStride + i];
    velMass[i].z =
        invTimeStep * coordsDelta[i].z - fact * forces[2 * forceStride + i];
  }

  return;
}

void CudaVelocityVerletIntegrator::updateVelocities(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(VelocityUpdateKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_CoordsDelta.getDeviceArray().data(),
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsRef.getDeviceArray().data(), m_Context->getForces()->xyz(),
      m_Context->getForceStride(), numAtoms, m_TimeStep));

  // The second kick gives the velocities components along the constraints,
  // which the next step's constraints would remove from its displacement.
  if (m_UsingHolonomicConstraints) {
    m_HolonomicConstraint->removeVelocityAlongHolonomicConstraints(
        m_Context->getVelocitiesInverseMasses().getDeviceArray().data());
  }

  return;
}

template <int blockSize, bool atRunStart>
__global__ static void KineticEnergyPartialSumsKernel(
    double *__restrict__ kineticEnergyPartialSums,
    const double4 *__restrict__ velMass,
    const double4 *__restrict__ laterVelocities,
    const double4 *__restrict__ coordsDelta, const double *__restrict__ forces,
    const int forceStride, const int numAtoms, const double timeStep) {
  constexpr double oneThird = 1.0 / 3.0;
  constexpr int numComponents = atRunStart ? 5 : 4;

  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double invTimeStep = 1.0 / timeStep;

  double sums[numComponents] = {};
  for (int i = index; i < numAtoms; i += stride) {
    const double4 v = velMass[i];
    const double4 u2 = laterVelocities[i];

    // The half-step velocities around the on-step one. A step has the earlier
    // one from its displacement. A run start rebuilds it with the half kick
    // reversed, which is 2 v - u2 because the on-step velocity satisfies the
    // constraints.
    const double3 u1 =
        atRunStart
            ? make_double3(2.0 * v.x - u2.x, 2.0 * v.y - u2.y, 2.0 * v.z - u2.z)
            : make_double3(invTimeStep * coordsDelta[i].x,
                           invTimeStep * coordsDelta[i].y,
                           invTimeStep * coordsDelta[i].z);

    const double earlierKineticEnergy =
        0.5 * (u1.x * u1.x + u1.y * u1.y + u1.z * u1.z) / v.w;
    const double onStepKineticEnergy =
        0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) / v.w;
    const double laterKineticEnergy =
        0.5 * (u2.x * u2.x + u2.y * u2.y + u2.z * u2.z) / v.w;

    sums[0] += oneThird * (earlierKineticEnergy + onStepKineticEnergy +
                           laterKineticEnergy);
    sums[1] += onStepKineticEnergy;
    sums[2] += earlierKineticEnergy;
    sums[3] += laterKineticEnergy;

    // The work of the forces over one step, from the energy gradient.
    if constexpr (atRunStart)
      sums[4] += timeStep * (forces[0 * forceStride + i] * v.x +
                             forces[1 * forceStride + i] * v.y +
                             forces[2 * forceStride + i] * v.z);
  }

  StoreTensorPartialSums<blockSize, numComponents>(kineticEnergyPartialSums,
                                                   sums);

  return;
}

void CudaVelocityVerletIntegrator::computeKineticEnergies(
    const bool atRunStart) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  // The later half-step velocities: the on-step velocities kicked by half a
  // step, without their components along the constraints, which the on-step
  // velocities do not have either.
  copy_DtoD_async<double4>(
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_KickedVelocities.getDeviceArray().data(), numAtoms, *m_Stream);
  cudaCheckLaunch(HalfKickKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_KickedVelocities.getDeviceArray().data(), m_Context->getForces()->xyz(),
      m_Context->getForceStride(), numAtoms, m_TimeStep));
  if (m_UsingHolonomicConstraints) {
    m_HolonomicConstraint->removeVelocityAlongHolonomicConstraints(
        m_KickedVelocities.getDeviceArray().data());
  }

  if (atRunStart) {
    cudaCheckLaunch(
        KineticEnergyPartialSumsKernel<numThreads, true>
        <<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_KineticEnergyPartialSums.getDeviceArray().data(),
            m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
            m_KickedVelocities.getDeviceArray().data(),
            m_CoordsDelta.getDeviceArray().data(),
            m_Context->getForces()->xyz(), m_Context->getForceStride(),
            numAtoms, m_TimeStep));

    // The work estimates the energies of the steps before the start.
    cudaCheckLaunch(
        FinalizeTensorPartialSumsKernel<numThreads, 1>
        <<<1, numThreads, 0, *m_Stream>>>(
            m_HighFrequencyTerms.getDeviceArray().data() + 6,
            m_KineticEnergyPartialSums.getDeviceArray().data() + 4 * numBlocks,
            numBlocks));
  } else {
    cudaCheckLaunch(
        KineticEnergyPartialSumsKernel<numThreads, false>
        <<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_KineticEnergyPartialSums.getDeviceArray().data(),
            m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
            m_KickedVelocities.getDeviceArray().data(),
            m_CoordsDelta.getDeviceArray().data(),
            m_Context->getForces()->xyz(), m_Context->getForceStride(),
            numAtoms, m_TimeStep));
  }

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 4>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_KineticEnergyEstimators.getDeviceArray().data(),
          m_KineticEnergyPartialSums.getDeviceArray().data(), numBlocks));

  return;
}

// The on-step velocities that a step with the displacements coordsDelta gives
// before its velocity constraints: the half-step velocities kicked by the
// second half step.
__global__ static void StepVelocityKernel(
    double4 *__restrict__ velocities, const double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ velMass, const double *__restrict__ forces,
    const int forceStride, const int numAtoms, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double invTimeStep = 1.0 / timeStep;

  for (int i = index; i < numAtoms; i += stride) {
    const double fact = 0.5 * timeStep * velMass[i].w;

    velocities[i].x =
        invTimeStep * coordsDelta[i].x - fact * forces[0 * forceStride + i];
    velocities[i].y =
        invTimeStep * coordsDelta[i].y - fact * forces[1 * forceStride + i];
    velocities[i].z =
        invTimeStep * coordsDelta[i].z - fact * forces[2 * forceStride + i];
    velocities[i].w = velMass[i].w;
  }

  return;
}

void CudaVelocityVerletIntegrator::computePressure(void) {
  // The constraint forces are those of the latest step's velocity constraints:
  // each atom's mass times the change they make to its on-step velocity, over
  // half a step, at the current coordinates. Both velocities are rebuilt from
  // the step's displacement and the forces, because at a run start the
  // context's velocities can come from a file instead of that step. After a
  // step they equal the context's.
  if (m_UsingHolonomicConstraints) {
    const int numAtoms = m_Context->getNumAtoms();

    constexpr int numThreads = 256;
    const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

    cudaCheckLaunch(StepVelocityKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
        m_KickedVelocities.getDeviceArray().data(),
        m_CoordsDelta.getDeviceArray().data(),
        m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
        m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms,
        m_TimeStep));
    m_HolonomicConstraint->removeVelocityAlongHolonomicConstraints(
        m_KickedVelocities.getDeviceArray().data());
    m_PressureCalculator.computeHolonomicConstraintResidualVirial(
        m_Context->getCoordinatesChargesDP(), m_KickedVelocities, m_CoordsDelta,
        m_Context->getVelocitiesInverseMasses(), m_Context->getForces()->xyz(),
        m_Context->getForceStride(), 1.0 / m_TimeStep, 0.5 * m_TimeStep);
  }

  // The kinetic tensor of the on-step velocities: the calculator takes two
  // velocity fields as displacements over a time, here both the velocities over
  // a unit time.
  m_PressureCalculator.computeKineticPressureTensor(
      m_Context->getVelocitiesInverseMasses(),
      m_Context->getVelocitiesInverseMasses(),
      m_Context->getVelocitiesInverseMasses(), 1.0);

  m_PressureCalculator.computePressure(m_Context->getVirial(),
                                       m_Context->getVolume(),
                                       m_UsingHolonomicConstraints);

  return;
}
