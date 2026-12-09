// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II,  Samarjeet Prasad
//
// ENDLICENSE

#include "CudaLeapFrogIntegrator.h"

#include "ApoCharmmError.h"
#include "RestartIO.h"
#include "cuda_utils.h"
#include "gpu_utils.h"

#include <array>
#include <filesystem>
#include <string>
#include <vector_functions.h>

CudaLeapFrogIntegrator::CudaLeapFrogIntegrator(const double timeStep)
    : CudaIntegrator(timeStep), m_CoordsDelta(), m_CoordsDeltaOld(),
      m_HasStartUpDisplacements(false) {}

const char *CudaLeapFrogIntegrator::getIntegratorName(void) const {
  return "CudaLeapFrogIntegrator";
}

const CudaContainer<double4> &
CudaLeapFrogIntegrator::getCoordsDelta(void) const {
  this->requireCurrentState();
  m_CoordsDelta.transferToHost(*m_Stream);
  return m_CoordsDelta;
}

const CudaContainer<double4> &
CudaLeapFrogIntegrator::getCoordsDeltaOld(void) const {
  this->requireCurrentState();
  m_CoordsDeltaOld.transferToHost(*m_Stream);
  return m_CoordsDeltaOld;
}

__global__ static void InitializationKernel(
    double4 *__restrict__ coordsDelta, double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ velMass, const double *__restrict__ forces,
    const int forceStride, const int numAtoms, const double forwardFactor,
    const double backwardFactor, const double timeStep) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double timeStep2 = timeStep * timeStep;

  for (int i = index; i < numAtoms; i += stride) {
    const double fx = forces[0 * forceStride + i];
    const double fy = forces[1 * forceStride + i];
    const double fz = forces[2 * forceStride + i];
    const double fact = 0.5 * timeStep2 * velMass[i].w;

    coordsDelta[i].x = forwardFactor * velMass[i].x - fact * fx;
    coordsDelta[i].y = forwardFactor * velMass[i].y - fact * fy;
    coordsDelta[i].z = forwardFactor * velMass[i].z - fact * fz;

    coordsDeltaOld[i].x = backwardFactor * velMass[i].x + fact * fx;
    coordsDeltaOld[i].y = backwardFactor * velMass[i].y + fact * fy;
    coordsDeltaOld[i].z = backwardFactor * velMass[i].z + fact * fz;
  }

  return;
}

__global__ static void
ShiftCoordinatesKernel(double4 *__restrict__ coordsCharges,
                       const double4 *__restrict__ coordsRef,
                       const double4 *__restrict__ coordsDelta,
                       const int numAtoms, const double sign) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    coordsCharges[i].x = coordsRef[i].x + sign * coordsDelta[i].x;
    coordsCharges[i].y = coordsRef[i].y + sign * coordsDelta[i].y;
    coordsCharges[i].z = coordsRef[i].z + sign * coordsDelta[i].z;
  }

  return;
}

__global__ static void SubtractCoordinatesKernel(
    double4 *__restrict__ difference, const double4 *__restrict__ coords,
    const double4 *__restrict__ coordsSubtracted, const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    difference[i].x = coords[i].x - coordsSubtracted[i].x;
    difference[i].y = coords[i].y - coordsSubtracted[i].y;
    difference[i].z = coords[i].z - coordsSubtracted[i].z;
  }

  return;
}

void CudaLeapFrogIntegrator::initializeImpl(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  // The trajectory starts without the net motion that dynamics removes.
  this->subtractCenterOfMassMotion(m_Context->getVelocitiesInverseMasses());

  if (m_UsingHolonomicConstraints) {
    // The starting coordinates may not satisfy the constraints.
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
  }

  m_Context->calculateForces();
  this->addStartUpRandomForces();

  // A Taylor expansion of the velocities and forces gives the displacements to
  // the next and from the previous coordinates.
  const double timeStep2 = m_TimeStep * m_TimeStep;
  const double backwardFactor = 2.0 * this->getVelocityFactor() * timeStep2;
  const double forwardFactor = this->getDisplacementFactor() * backwardFactor;

  cudaCheckLaunch(InitializationKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_CoordsDelta.getDeviceArray().data(),
      m_CoordsDeltaOld.getDeviceArray().data(),
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms,
      forwardFactor, backwardFactor, m_TimeStep));

  if (m_UsingHolonomicConstraints) {
    // The previous coordinates are constrained, then the next ones, and the
    // velocities are recomputed from the two constrained displacements. The
    // constraint routine therefore does not correct the velocities itself.
    cudaCheckLaunch(
        ShiftCoordinatesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
            m_CoordsRef.getDeviceArray().data(),
            m_CoordsDeltaOld.getDeviceArray().data(), numAtoms, -1.0));
    m_HolonomicConstraint->handleHolonomicConstraints(
        m_CoordsRef.getDeviceArray().data(), false);
    cudaCheckLaunch(
        SubtractCoordinatesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_CoordsDeltaOld.getDeviceArray().data(),
            m_CoordsRef.getDeviceArray().data(),
            m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
            numAtoms));

    cudaCheckLaunch(
        ShiftCoordinatesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
            m_CoordsRef.getDeviceArray().data(),
            m_CoordsDelta.getDeviceArray().data(), numAtoms, 1.0));
    m_HolonomicConstraint->handleHolonomicConstraints(
        m_CoordsRef.getDeviceArray().data(), false);
    cudaCheckLaunch(
        SubtractCoordinatesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_CoordsDelta.getDeviceArray().data(),
            m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
            m_CoordsRef.getDeviceArray().data(), numAtoms));

    this->computeOnStepVelocities();

    copy_DtoD_async<double4>(
        m_CoordsRef.getDeviceArray().data(),
        m_Context->getCoordinatesChargesDP().getDeviceArray().data(), numAtoms,
        *m_Stream);

    // The pressure of the starting state uses the virial of these constraint
    // forces: the difference between the constrained forward displacement and
    // the step that the forces, random ones included, take from the constrained
    // backward one.
    m_PressureCalculator.computeHolonomicConstraintResidualVirial(
        m_Context->getCoordinatesChargesDP(), m_CoordsDelta, m_CoordsDeltaOld,
        m_Context->getVelocitiesInverseMasses(), m_Context->getForces()->xyz(),
        m_Context->getForceStride(), this->getDisplacementFactor(),
        this->getForceFactor());
  }

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  m_HasStartUpDisplacements = true;

  return;
}

__global__ static void ReconstructOldDisplacementsKernel(
    double4 *__restrict__ coordsDeltaOld, const double4 *__restrict__ velMass,
    const double4 *__restrict__ coordsDelta, const int numAtoms,
    const double velocityFactor) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double invVelocityFactor = 1.0 / velocityFactor;

  for (int i = index; i < numAtoms; i += stride) {
    coordsDeltaOld[i].x = invVelocityFactor * velMass[i].x - coordsDelta[i].x;
    coordsDeltaOld[i].y = invVelocityFactor * velMass[i].y - coordsDelta[i].y;
    coordsDeltaOld[i].z = invVelocityFactor * velMass[i].z - coordsDelta[i].z;
  }

  return;
}

void CudaLeapFrogIntegrator::initializeFromRestartFileImpl(
    const std::filesystem::path &rstFilePath) {
  const int numAtoms = m_Context->getNumAtoms();
  const apo::RestartSnapshot snapshot =
      apo::ReadRestartFile(rstFilePath, numAtoms);

  APOCHARMM_REQUIRE(snapshot.dynamicsType == 1,
                    ApoCharmmErrorCode::NotImplemented,
                    "Only ordinary leapfrog (LDYNA=1) restarts are supported "
                    "in restart file \"" +
                        rstFilePath.string() + "\"");

  m_Context->requireCrystalBox();

  APOCHARMM_REQUIRE(
      snapshot.crystal == m_Context->getCrystalType(),
      ApoCharmmErrorCode::InvalidArgument,
      "Restart crystal type does not match the configured CharmmContext");

  APOCHARMM_REQUIRE(snapshot.nativeKind.empty() ||
                        snapshot.nativeKind == this->getRestartKind(),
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

  this->validateRestartSnapshot(snapshot);
  this->restoreRestartRng(snapshot);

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
    m_CoordsDelta[i].x = snapshot.deltas[i][0];
    m_CoordsDelta[i].y = snapshot.deltas[i][1];
    m_CoordsDelta[i].z = snapshot.deltas[i][2];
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

  // The !X, Y, Z block holds the displacement to the next coordinates. The one
  // into the current coordinates follows from the on-step velocities, which
  // average the two.
  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;
  cudaCheckLaunch(ReconstructOldDisplacementsKernel<<<numBlocks, numThreads, 0,
                                                      *m_Stream>>>(
      m_CoordsDeltaOld.getDeviceArray().data(),
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_CoordsDelta.getDeviceArray().data(), numAtoms,
      this->getVelocityFactor()));

  this->updateSinglePrecisionCoordinates();
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  m_HasStartUpDisplacements = false;

  if (snapshot.nativeKind.empty() && snapshot.heatingSteps == 0) {
    // A CHARMM restart written with JHSTRT=0 asks for a fresh start: the
    // displacements are regenerated from the velocities and forces rather than
    // taken from the !X, Y, Z block. Native apoCHARMM files always keep their
    // displacements. The neighbor list still describes the pre-restart
    // coordinates and calculateForces() does not rebuild it, so rebuild it
    // first.
    m_Context->resetNeighborList();
    this->initialize();
  }

  // The file's thermostat and barostat state is installed after any
  // regeneration.
  this->restoreRestartExtendedState(snapshot);

  return;
}

__global__ static void
VelocityUpdateKernel(double4 *__restrict__ coordsDelta,
                     double4 *__restrict__ velMass,
                     const double4 *__restrict__ coordsCharges,
                     const double4 *__restrict__ coordsRef,
                     const double4 *__restrict__ coordsDeltaOld,
                     const int numAtoms, const double velocityFactor) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    coordsDelta[i].x = coordsCharges[i].x - coordsRef[i].x;
    coordsDelta[i].y = coordsCharges[i].y - coordsRef[i].y;
    coordsDelta[i].z = coordsCharges[i].z - coordsRef[i].z;

    velMass[i].x = velocityFactor * (coordsDelta[i].x + coordsDeltaOld[i].x);
    velMass[i].y = velocityFactor * (coordsDelta[i].y + coordsDeltaOld[i].y);
    velMass[i].z = velocityFactor * (coordsDelta[i].z + coordsDeltaOld[i].z);
  }

  return;
}

void CudaLeapFrogIntegrator::propagateOneStepImpl(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  // The step moves the atoms by the displacement that the step before it, or
  // the start-up, computed, and evaluates the forces at the new coordinates.
  this->applyCoordsDelta();
  this->prepareStep();
  const bool pressureDue = this->computeStepForces();
  this->updatePositions();
  this->applyHolonomicConstraints(pressureDue);

  cudaCheckLaunch(VelocityUpdateKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_CoordsDelta.getDeviceArray().data(),
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsRef.getDeviceArray().data(),
      m_CoordsDeltaOld.getDeviceArray().data(), numAtoms,
      this->getVelocityFactor()));

  this->computeKineticEnergies(m_KineticEnergyEstimators, m_CoordsDelta,
                               m_CoordsDeltaOld);
  this->updateHighFrequencyTerms(this->areEnergiesDueAfterStep());
  this->updateAverageTemperature();

  if (pressureDue)
    this->computeStepPressure();

  this->finishStep();

  return;
}

void CudaLeapFrogIntegrator::resizeAtomArrays(const int numAtoms) {
  CudaIntegrator::resizeAtomArrays(numAtoms);
  m_CoordsDelta.resize(numAtoms);
  m_CoordsDeltaOld.resize(numAtoms);
  return;
}

__global__ static void ZeroFixedAtomMotionKernel(
    double4 *__restrict__ velMass, double4 *__restrict__ coordsDelta,
    double4 *__restrict__ coordsDeltaOld,
    const int *__restrict__ fixedAtomFlags, const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    if (fixedAtomFlags[i] != 0) {
      velMass[i].x = 0.0;
      velMass[i].y = 0.0;
      velMass[i].z = 0.0;
      coordsDelta[i].x = 0.0;
      coordsDelta[i].y = 0.0;
      coordsDelta[i].z = 0.0;
      coordsDeltaOld[i].x = 0.0;
      coordsDeltaOld[i].y = 0.0;
      coordsDeltaOld[i].z = 0.0;
    }
  }

  return;
}

void CudaLeapFrogIntegrator::zeroFixedAtomMotion(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      ZeroFixedAtomMotionKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
          m_CoordsDelta.getDeviceArray().data(),
          m_CoordsDeltaOld.getDeviceArray().data(),
          m_Context->getFixedAtomFlags().getDeviceArray().data(), numAtoms));
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

void CudaLeapFrogIntegrator::removeCenterOfMassMotion(void) {
  this->subtractCenterOfMassMotion(m_CoordsDeltaOld);
  return;
}

__global__ static void InvertAsymmetricDisplacementKernel(
    double4 *__restrict__ coordsDelta, double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ coordsCharges, const int2 *__restrict__ groups,
    const int numGroups, const double boxDimX) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numGroups; i += stride) {
    const int2 group = groups[i];

    double gx = 0.0;
    for (int j = group.x; j <= group.y; j++)
      gx += coordsCharges[j].x;
    gx /= static_cast<double>(group.y - group.x + 1);

    // Image centering moves exactly these groups by one box length along x: it
    // makes the same test on the same coordinates.
    if (gx < -0.5 * boxDimX || gx > 0.5 * boxDimX) {
      for (int j = group.x; j <= group.y; j++) {
        coordsDelta[j].y *= -1.0;
        coordsDelta[j].z *= -1.0;
        coordsDeltaOld[j].y *= -1.0;
        coordsDeltaOld[j].z *= -1.0;
      }
    }
  }

  return;
}

void CudaLeapFrogIntegrator::resetNeighborList(void) {
  if (m_Context->getForceManager()->getPeriodicBoundaryCondition() ==
      PBC::P21) {
    const CudaContainer<int2> &groups =
        m_Context->getForceManager()->getPsf()->getGroups();
    const int numGroups = static_cast<int>(groups.size());

    if (numGroups > 0) {
      constexpr int numThreads = 256;
      const int numBlocks = (numGroups + numThreads - 1) / numThreads;
      cudaCheckLaunch(
          InvertAsymmetricDisplacementKernel<<<numBlocks, numThreads, 0,
                                               *m_Stream>>>(
              m_CoordsDelta.getDeviceArray().data(),
              m_CoordsDeltaOld.getDeviceArray().data(),
              m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
              groups.getDeviceArray().data(), numGroups,
              m_Context->getBoxDimensions()[0]));
      cudaCheck(cudaStreamSynchronize(*m_Stream));
    }
  }

  CudaIntegrator::resetNeighborList();

  return;
}

void CudaLeapFrogIntegrator::computeStartUpState(void) {
  CudaLeapFrogIntegrator::initializeImpl();
  return;
}

template <int blockSize, bool computesWork>
__global__ static void
KineticEnergyPartialSumsKernel(double *__restrict__ kineticEnergyPartialSums,
                               const double4 *__restrict__ velMass,
                               const double4 *__restrict__ coordsDelta,
                               const double4 *__restrict__ coordsDeltaOld,
                               const double *__restrict__ forces,
                               const int forceStride, const int numAtoms,
                               const double timeStep) {
  constexpr double oneThird = 1.0 / 3.0;
  constexpr int numComponents = computesWork ? 5 : 4;

  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const double invTimeStep = 1.0 / timeStep;

  double sums[numComponents] = {};
  for (int i = index; i < numAtoms; i += stride) {
    const double4 u1 = make_double4(coordsDeltaOld[i].x * invTimeStep,
                                    coordsDeltaOld[i].y * invTimeStep,
                                    coordsDeltaOld[i].z * invTimeStep, 0.0);
    const double4 v = velMass[i];
    const double4 u2 = make_double4(coordsDelta[i].x * invTimeStep,
                                    coordsDelta[i].y * invTimeStep,
                                    coordsDelta[i].z * invTimeStep, 0.0);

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
    if constexpr (computesWork) {
      sums[4] += timeStep * (forces[0 * forceStride + i] * v.x +
                             forces[1 * forceStride + i] * v.y +
                             forces[2 * forceStride + i] * v.z);
    }
  }

  StoreTensorPartialSums<blockSize, numComponents>(kineticEnergyPartialSums,
                                                   sums);

  return;
}

void CudaLeapFrogIntegrator::computeRunStartState(const bool energiesNeeded,
                                                  const bool pressureNeeded) {
  // A run that continues earlier steps has their kinetic energies and needs
  // nothing else unless a starting subscriber reports the starting state.
  if (m_HasKineticEnergyHistory && !energiesNeeded && !pressureNeeded)
    return;

  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  // The forces, the energies, and the virial at the starting coordinates.
  if (energiesNeeded || pressureNeeded)
    m_Context->calculateForces(false, energiesNeeded, pressureNeeded);

  // The kinetic energies of the starting state, from the displacements into and
  // out of the current coordinates, and the work of the forces over one step,
  // which estimates the energies of the steps before it.
  cudaCheckLaunch(
      KineticEnergyPartialSumsKernel<numThreads, true>
      <<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_KineticEnergyPartialSums.getDeviceArray().data(),
          m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
          m_CoordsDelta.getDeviceArray().data(),
          m_CoordsDeltaOld.getDeviceArray().data(),
          m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms,
          m_TimeStep));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 4>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_KineticEnergyEstimators.getDeviceArray().data(),
          m_KineticEnergyPartialSums.getDeviceArray().data(), numBlocks));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 1>
      <<<1, numThreads, 0, *m_Stream>>>(
          m_HighFrequencyTerms.getDeviceArray().data() + 6,
          m_KineticEnergyPartialSums.getDeviceArray().data() + 4 * numBlocks,
          numBlocks));

  this->computeRunStartHighFrequencyTerms(energiesNeeded);

  if (pressureNeeded) {
    // The start-up kept the virial of its constraint forces. A continuing run
    // infers the constraint forces of its last step from the displacements.
    if (m_UsingHolonomicConstraints && !m_HasStartUpDisplacements) {
      m_PressureCalculator.computeHolonomicConstraintResidualVirial(
          m_Context->getCoordinatesChargesDP(), m_CoordsDelta, m_CoordsDeltaOld,
          m_Context->getVelocitiesInverseMasses(),
          m_Context->getForces()->xyz(), m_Context->getForceStride(),
          this->getDisplacementFactor(), this->getForceFactor());
    }

    m_PressureCalculator.computeKineticPressureTensor(
        m_CoordsDelta, m_CoordsDeltaOld,
        m_Context->getVelocitiesInverseMasses(), m_TimeStep);
    m_PressureCalculator.computePressure(m_Context->getVirial(),
                                         m_Context->getVolume(),
                                         m_UsingHolonomicConstraints);
  }

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

double CudaLeapFrogIntegrator::getDisplacementFactor(void) const { return 1.0; }

double CudaLeapFrogIntegrator::getForceFactor(void) const {
  return (m_TimeStep * m_TimeStep);
}

double CudaLeapFrogIntegrator::getVelocityFactor(void) const {
  return (0.5 / m_TimeStep);
}

std::string CudaLeapFrogIntegrator::getRestartKind(void) const {
  return "LEAPFROG";
}

__global__ static void PositionUpdateKernel(
    double4 *__restrict__ coordsCharges, double4 *__restrict__ coordsDelta,
    const double4 *__restrict__ coordsDeltaOld,
    const double4 *__restrict__ velMass, const int *__restrict__ fixedAtomFlags,
    const double *__restrict__ forces, const int forceStride,
    const int numAtoms, const double displacementFactor,
    const double forceFactor) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    if (fixedAtomFlags[i] != 0) {
      coordsDelta[i].x = 0.0;
      coordsDelta[i].y = 0.0;
      coordsDelta[i].z = 0.0;
    } else {
      const double fact = forceFactor * velMass[i].w;

      coordsDelta[i].x = displacementFactor * coordsDeltaOld[i].x -
                         fact * forces[0 * forceStride + i];
      coordsDelta[i].y = displacementFactor * coordsDeltaOld[i].y -
                         fact * forces[1 * forceStride + i];
      coordsDelta[i].z = displacementFactor * coordsDeltaOld[i].z -
                         fact * forces[2 * forceStride + i];
    }

    coordsCharges[i].x += coordsDelta[i].x;
    coordsCharges[i].y += coordsDelta[i].y;
    coordsCharges[i].z += coordsDelta[i].z;
  }

  return;
}

void CudaLeapFrogIntegrator::updatePositions(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(PositionUpdateKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsDelta.getDeviceArray().data(),
      m_CoordsDeltaOld.getDeviceArray().data(),
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_Context->getFixedAtomFlags().getDeviceArray().data(),
      m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms,
      this->getDisplacementFactor(), this->getForceFactor()));

  return;
}

void CudaLeapFrogIntegrator::addStartUpRandomForces(void) { return; }

void CudaLeapFrogIntegrator::validateRestartSnapshot(
    const apo::RestartSnapshot &snapshot) const {
  APOCHARMM_REQUIRE((snapshot.hdot == std::array<double, 6>{}) &&
                        snapshot.pnhv == 0.0 && snapshot.pnhf == 0.0,
                    ApoCharmmErrorCode::InvalidArgument,
                    "This integrator cannot restore the piston or Nose-Hoover "
                    "thermostat state of the restart file");
  return;
}

void CudaLeapFrogIntegrator::restoreRestartRng(
    const apo::RestartSnapshot &snapshot) {
  static_cast<void>(snapshot);
  return;
}

void CudaLeapFrogIntegrator::restoreRestartExtendedState(
    const apo::RestartSnapshot &snapshot) {
  static_cast<void>(snapshot);
  return;
}

void CudaLeapFrogIntegrator::applyCoordsDelta(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  copy_DtoD_async<double4>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsRef.getDeviceArray().data(), numAtoms, *m_Stream);
  cudaCheckLaunch(
      ShiftCoordinatesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
          m_CoordsRef.getDeviceArray().data(),
          m_CoordsDelta.getDeviceArray().data(), numAtoms, 1.0));

  return;
}

void CudaLeapFrogIntegrator::prepareStep(void) {
  const int numAtoms = m_Context->getNumAtoms();

  // The displacement that moved the atoms is now the one into the current
  // coordinates.
  copy_DtoD_async<double4>(m_CoordsDelta.getDeviceArray().data(),
                           m_CoordsDeltaOld.getDeviceArray().data(), numAtoms,
                           *m_Stream);
  this->updateSinglePrecisionCoordinates();
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  this->updateNeighborListIfDue();

  // A center-of-mass step removes the net motion before the step computes the
  // displacement to the next coordinates. It belongs to the coordinates the
  // step has reached, so the completed-step count after the step selects it.
  this->removeCenterOfMassMotionIfDue(m_TotNumSteps + 1ULL);

  copy_DtoD_async<double4>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsRef.getDeviceArray().data(), numAtoms, *m_Stream);

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  m_HasStartUpDisplacements = false;

  return;
}

bool CudaLeapFrogIntegrator::computeStepForces(void) {
  const bool pressureDue = this->isPressureDueAfterStep();

  m_Context->calculateForces(false, this->areEnergiesDueAfterStep(),
                             pressureDue);

  return pressureDue;
}

void CudaLeapFrogIntegrator::applyHolonomicConstraints(
    const bool computeVirial) {
  if (!m_UsingHolonomicConstraints)
    return;

  m_HolonomicConstraint->handleHolonomicConstraints(
      m_CoordsRef.getDeviceArray().data(), false);

  if (computeVirial) {
    m_PressureCalculator.computeHolonomicConstraintVirial(
        m_CoordsRef, m_Context->getCoordinatesChargesDP(), m_CoordsDelta,
        m_Context->getVelocitiesInverseMasses(), this->getForceFactor());
  }

  return;
}

void CudaLeapFrogIntegrator::updateCoordsDeltaAfterHolonomicConstraint(
    CudaContainer<double4> &coordsDelta) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      SubtractCoordinatesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          coordsDelta.getDeviceArray().data(),
          m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
          m_CoordsRef.getDeviceArray().data(), numAtoms));

  return;
}

__global__ static void
OnStepVelocityKernel(double4 *__restrict__ velMass,
                     const double4 *__restrict__ coordsDelta,
                     const double4 *__restrict__ coordsDeltaOld,
                     const int numAtoms, const double velocityFactor) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    velMass[i].x = velocityFactor * (coordsDelta[i].x + coordsDeltaOld[i].x);
    velMass[i].y = velocityFactor * (coordsDelta[i].y + coordsDeltaOld[i].y);
    velMass[i].z = velocityFactor * (coordsDelta[i].z + coordsDeltaOld[i].z);
  }

  return;
}

void CudaLeapFrogIntegrator::computeOnStepVelocities(void) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(OnStepVelocityKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_CoordsDelta.getDeviceArray().data(),
      m_CoordsDeltaOld.getDeviceArray().data(), numAtoms,
      this->getVelocityFactor()));

  return;
}

void CudaLeapFrogIntegrator::computeKineticEnergies(
    CudaContainer<double> &kineticEnergyEstimators,
    const CudaContainer<double4> &coordsDelta,
    const CudaContainer<double4> &coordsDeltaOld) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int numThreads = 256;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      KineticEnergyPartialSumsKernel<numThreads, false>
      <<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_KineticEnergyPartialSums.getDeviceArray().data(),
          m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
          coordsDelta.getDeviceArray().data(),
          coordsDeltaOld.getDeviceArray().data(), nullptr, 0, numAtoms,
          m_TimeStep));

  cudaCheckLaunch(
      FinalizeTensorPartialSumsKernel<numThreads, 4>
      <<<1, numThreads, 0, *m_Stream>>>(
          kineticEnergyEstimators.getDeviceArray().data(),
          m_KineticEnergyPartialSums.getDeviceArray().data(), numBlocks));

  return;
}

void CudaLeapFrogIntegrator::computeStepPressure(void) {
  m_PressureCalculator.computeKineticPressureTensor(
      m_CoordsDelta, m_CoordsDeltaOld, m_Context->getVelocitiesInverseMasses(),
      m_TimeStep);

  m_PressureCalculator.computePressure(m_Context->getVirial(),
                                       m_Context->getVolume(),
                                       m_UsingHolonomicConstraints);

  m_PressureCalculator.updateAverages();

  return;
}

void CudaLeapFrogIntegrator::finishStep(void) {
  const int numAtoms = m_Context->getNumAtoms();

  // The reports describe the coordinates the step evaluated. The next step
  // moves the atoms by the new displacement.
  copy_DtoD_async<double4>(
      m_CoordsRef.getDeviceArray().data(),
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(), numAtoms,
      *m_Stream);

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}
